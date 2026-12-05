//! Rayleigh pressure from a 5 mm × 25 mm array on the superior sagittal sinus.
//!
//! The array is a flat rectangular matrix of baffled elements on the midline
//! superior wall of the sinus, long axis anterior–posterior, normal pointing
//! inferior. Each target is focused with geometric delays in homogeneous brain
//! (1546 m/s, the 0.7 dB/(MHz·cm) absorption of `linear_array_neuromodulation`)
//! and written as one float32 NIfTI on the MNI ICBM152 nonlinear asymmetric
//! 2009b T1 high-res grid: shape 394×466×378, 0.5 mm, origin (−98, −134, −72),
//! sform code 4. Zeros fill every voxel outside the forward beam mask.
//!
//! Carrier is 2 MHz, the highest frequency that still penetrates. A 5 mm
//! elevation does not make a tight spot at these depths, and it does not make
//! the focus the brightest point on the ray. On a 5×30 mm aperture at 2 MHz
//! the continuous Rayleigh integral gives |p|(focus)/|p|(10 mm back) ≈ 1.1 at
//! 60 mm and ≈ 0.84 at 80 mm, with the ray maximum about 9 mm from the array.
//! Every target is 70–100 mm from this wall, so geometric delays cannot put
//! the peak on the focus. The sidecar records the measured ratio.
//!
//! This is not a PSTD run, and it does not march the wave solver on the
//! 0.5 mm template. `rayleigh_pressure` is evaluated at the template voxel
//! centres that lie in the beam mask.
//!
//! The default output directory is `target/sss_mni_rayleigh`, which git
//! ignores. Do not commit the volumes. A name passed to `--out` is also
//! matched by the `pressure_*.nii.gz` rules in `.gitignore`.
//!
//! ```text
//! cargo run -p kwavers --release --example sss_mni_rayleigh -- --out target/sss_mni_rayleigh
//! cargo run -p kwavers --release --example sss_mni_rayleigh -- --out target/sss_mni_rayleigh --only vim
//! cargo run -p kwavers --release --example sss_mni_rayleigh -- --sweep
//! cargo run -p kwavers --release --example sss_mni_rayleigh -- --lcmv
//! ```
//!
//! `--only` takes `vim`, `cm`, `vcvs`, `sgc`, `nac`, `vep`, `acc`, or `all`.
//!
//! `--lcmv` rebuilds the 3-axis LCMV operator with `rayleigh_pressure`. The
//! published solve penalizes only the focal plane outside a 3 mm guard; the
//! axial trace was displayed after normalizing to its own maximum, and the
//! k-Wave focus search blanked the first 12 mm. The same weights with the
//! axial ridge added to the penalty are reported beside it. Neither puts the
//! global maximum on a target 70–100 mm away.

#![expect(
    clippy::print_stdout,
    reason = "an example is a program; its progress and output paths on stdout are its user interface"
)]

use anyhow::{anyhow, bail, Context, Result};
use eunomia::convert::IntegerTarget;
use eunomia::Complex64;
use eunomia::FloatElement;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use kwavers_core::constants::acoustic_parameters::NP_TO_DB;
use kwavers_transducer::transducers::physics::{
    rayleigh_pressure, PlanarAperture, PlanarApertureShape, RayleighIntegralSpec,
};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Drive frequency, hertz. 2 MHz is the highest carrier that still penetrates;
/// the same bound is the best focus this aperture can form.
const FREQUENCY_HZ: f64 = 2.0e6;
/// Brain sound speed, m/s. `SOUND_SPEED_BRAIN` in `kwavers-core`.
const SOUND_SPEED_M_S: f64 = 1546.0;
/// Gray-matter power-law absorption at 1 MHz, dB/(MHz·cm). Exponent 1.
const ALPHA_DB_CM_MHZ: f64 = 0.7;
/// Uniform surface-pressure amplitude on every element, pascals.
const SURFACE_PRESSURE_PA: f64 = 1.0e5;
/// Kerf as a fraction of pitch, matching the linear-array example.
const KERF_FRACTION: f64 = 0.1;
/// Gauss–Legendre nodes along each edge of a sub-wavelength element.
const QUADRATURE_ORDER: usize = 4;
/// Beam mask radius about the array-to-focus segment, millimetres.
const BEAM_RADIUS_MM: f64 = 18.0;
/// How far past the focus the mask extends, millimetres.
const PAST_FOCUS_MM: f64 = 12.0;
/// Closest voxel centres to the baffle, millimetres. Keeps 1/R off the elements.
const STANDOFF_MM: f64 = 3.0;

/// Template grid of `3d.nii.gz` (MNI ICBM152 nlin asym 09b T1, high-res).
const SHAPE: [usize; 3] = [394, 466, 378];
const SPACING_MM: f64 = 0.5;
const ORIGIN_MM: [f64; 3] = [-98.0, -134.0, -72.0];

/// One published right-hemisphere focus. Positive x is the right hemisphere.
struct Focus {
    /// File stem: `pressure_<key>.nii.gz`.
    key: &'static str,
    /// Short anatomical name printed with the run.
    name: &'static str,
    /// MNI coordinate in millimetres, (x, y, z).
    mni_mm: [f64; 3],
    /// Where the coordinate is published.
    citation: &'static str,
}

/// Foci that have a citable MNI point. ANT is omitted; see [`skipped_targets`].
const FOCI: &[Focus] = &[
    Focus {
        key: "vim",
        name: "ventral intermediate nucleus",
        // Horn et al., NeuroImage 150:395–404 (2017), Table 1, essential-tremor
        // VIM: age-matched probabilistic map of Papavassiliou et al. (2004).
        // doi:10.1016/j.neuroimage.2017.02.004. Right-hemisphere sign.
        mni_mm: [13.05, -18.38, -2.01],
        citation: "Horn 2017 NeuroImage Table 1, VIM (Papavassiliou 2004), right",
    },
    Focus {
        key: "cm",
        name: "centromedian / parafascicular / VOI complex",
        // Same table, Tourette row labelled CM/Pv/VOI (Ackermans et al. 2011).
        // This is the published MNI point that names CM. It is not an
        // epilepsy-trial coordinate; those series report AC–PC locations.
        mni_mm: [5.54, -15.81, -3.25],
        citation: "Horn 2017 NeuroImage Table 1, CM/Pv/VOI (Ackermans 2011), right",
    },
    Focus {
        key: "vcvs",
        name: "ventral capsule / ventral striatum",
        // Li et al., Nat Commun 11:3364 (2020), Table 2, VC/VS column, the
        // Tsai et al. tip after the paper's MNI map.
        // doi:10.1038/s41467-020-16734-3
        mni_mm: [7.92, 5.51, -9.01],
        citation: "Li 2020 Nat Commun Table 2, VC/VS (Tsai), right",
    },
    Focus {
        key: "sgc",
        name: "subgenual / subcallosal cingulate",
        // Horn 2017 Table 1, treatment-resistant depression, subcallosal
        // cingulate (Hamani et al. 2009). Same structure as SGC in that literature.
        mni_mm: [7.35, 23.75, -11.60],
        citation: "Horn 2017 NeuroImage Table 1, subcallosal cingulate (Hamani 2009), right",
    },
    Focus {
        key: "nac",
        name: "nucleus accumbens",
        // Li 2020 Table 2, NAcc column, the Sturm et al. tip in MNI.
        mni_mm: [6.98, 3.69, -10.55],
        citation: "Li 2020 Nat Commun Table 2, NAcc (Sturm), right",
    },
    Focus {
        key: "vep",
        name: "ventral pallidum",
        // Babu, Kadavigere, Koteshwara, Sathian, Rai, Sci Rep (2020),
        // doi:10.1038/s41598-020-73221-x, Table 3. Right ventral-pallidum
        // grey-matter peak correlated with hours of practice. Not a DBS contact.
        mni_mm: [14.0, 4.0, -3.0],
        citation: "Babu 2020 Sci Rep Table 3, right ventral pallidum GMV peak",
    },
    Focus {
        key: "acc",
        name: "dorsal anterior cingulate",
        // Dougherty et al., J Neurosurg 125:1087–1093 (2016),
        // doi:10.3171/2015.9.JNS151387. dACC perfusion peak while the ventral
        // VC/VS contact was on. Not a stereotactic electrode coordinate.
        mni_mm: [10.0, 32.0, 18.0],
        citation: "Dougherty 2016 J Neurosurg, dACC rCBF peak (10, 32, 18)",
    },
];

/// Why ANT has no volume. Printed at the start of every run.
fn skipped_targets() {
    println!(
        "skipped ant: no peer-reviewed MNI (x, y, z) was found to quote. \
         SANTE and the papers that restate it give AC–PC coordinates \
         (about 5–6 mm lateral, 0–2 mm anterior to the midcommissural point, \
         10–12 mm superior), not an MNI triple."
    );
}

/// Array centre, millimetres, inside the sinus and against its superior wall.
///
/// Read from `mni_icbm152_t1_tal_nlin_asym_09b_hires.nii`, the same
/// 394×466×378, 0.5 mm, origin (−98, −134, −72) grid as `3d.nii.gz`. At x = 0,
/// walking down from the bone minimum under the scalp (T1 ≈ 13–15), the inner
/// table is the first voxel whose T1 crosses 35. Over the 25 mm footprint
/// y ∈ [−37.5, −12.5] that surface is z = 85.0–86.5 mm. z = 93 was still in
/// the scalp, above the bone trough at z ≈ 90.
///
/// The plane is z = 84.5 mm, half a millimetre inside the lowest point of that
/// wall, so the whole footprint is in the lumen and the anterior edge touches
/// the wall. y = −25 mm is the middle of that flat parietal roof. x = 0 is the
/// midline. Reis et al., Surg Neurol Int 6:121 (2015), and Oberman et al.,
/// Surg Neurol Int 11:309 (2020), put the mid-parietal sinus about 7 mm wide,
/// often a few millimetres right of midline; the 5 mm width fits, on the
/// midline that was asked for. The normal is (0, 0, −1).
const ARRAY_CENTER_MM: [f64; 3] = [0.0, -25.0, 84.5];
/// Anterior–posterior length and left–right width of the footprint, millimetres.
const APERTURE_AP_MM: f64 = 25.0;
const APERTURE_LR_MM: f64 = 5.0;

fn main() -> Result<()> {
    let (out_dir, only, sweep, lcmv) = parse_args();
    if sweep {
        return sweep_layouts();
    }
    if lcmv {
        return lcmv_study();
    }
    fs::create_dir_all(&out_dir)?;
    println!(
        "frequency 2 MHz. A 5×25 mm aperture at this carrier does not put the \
         peak on a focus 70–100 mm away: the ray maximum stays near the array, \
         and |p| 10 mm back toward the array exceeds |p| at the focus."
    );
    println!(
        "array centre MNI mm: ({:.1}, {:.1}, {:.1}), normal inferior, long axis A–P, footprint {:.0}×{:.0} mm",
        ARRAY_CENTER_MM[0], ARRAY_CENTER_MM[1], ARRAY_CENTER_MM[2], APERTURE_LR_MM, APERTURE_AP_MM
    );
    skipped_targets();

    let steer_limit_deg = steer_limit_deg();
    let lr = axis_layout(APERTURE_LR_MM * 1.0e-3, steer_limit_deg);
    let ap = axis_layout(APERTURE_AP_MM * 1.0e-3, steer_limit_deg);
    println!(
        "elements {} × {} (L–R × A–P), pitch {:.3} × {:.3} mm, element {:.3} × {:.3} mm, outline {:.2} × {:.2} mm, surface 100 kPa, f = 2 MHz",
        lr.centres_m.len(),
        ap.centres_m.len(),
        lr.pitch_m * 1.0e3,
        ap.pitch_m * 1.0e3,
        lr.element_m * 1.0e3,
        ap.element_m * 1.0e3,
        outline_mm(&lr.centres_m, lr.element_m),
        outline_mm(&ap.centres_m, ap.element_m)
    );
    println!("pitch is grating-lobe-free to {steer_limit_deg:.1}°, which covers every target");

    let spec = propagation_spec(QUADRATURE_ORDER)?;
    for focus in selected(only.as_deref())? {
        let steer = steer_from_inferior_deg(ARRAY_CENTER_MM, focus.mni_mm);
        println!(
            "{key}: {name} at ({x:.2}, {y:.2}, {z:.2}) mm — {citation}",
            key = focus.key,
            name = focus.name,
            x = focus.mni_mm[0],
            y = focus.mni_mm[1],
            z = focus.mni_mm[2],
            citation = focus.citation
        );
        println!("  steer from inferior: {steer:.1}° (grating-lobe-free to {steer_limit_deg:.1}°)");
        if steer > steer_limit_deg {
            println!("  FLAGGED: steer exceeds the pitch limit, a grating lobe is in the field");
        }
        let started = Instant::now();
        let volume = propagate(focus, &lr, &ap, &spec)?;
        let path = out_dir.join(format!("pressure_{}.nii.gz", focus.key));
        write_template_nifti(&path, &volume)?;
        check_header(&path)?;
        let focus_pa = sample_mm(&volume, focus.mni_mm);
        let back_mm = back_toward_array(focus.mni_mm, 10.0);
        let back_pa = sample_mm(&volume, back_mm);
        let (ray_peak_pa, ray_peak_mm) = ray_peak(&volume, focus.mni_mm);
        let record = out_dir.join(format!("pressure_{}.json", focus.key));
        write_record(
            &record,
            focus,
            &lr,
            &ap,
            steer,
            steer_limit_deg,
            focus_pa,
            back_pa,
            ray_peak_pa,
            ray_peak_mm,
        )?;
        println!(
            "  wrote {} in {:.1}s; |p| focus {:.1} Pa, 10 mm back {:.1} Pa, ray peak {:.1} Pa at {:.1} mm",
            path.display(),
            started.elapsed().as_secs_f64(),
            focus_pa,
            back_pa,
            ray_peak_pa,
            ray_peak_mm
        );
    }
    Ok(())
}

/// One degree past the largest target angle, and at least 30°.
fn steer_limit_deg() -> f64 {
    let mut largest = 30.0_f64;
    for focus in FOCI {
        largest = largest.max(steer_from_inferior_deg(ARRAY_CENTER_MM, focus.mni_mm));
    }
    largest + 1.0
}

fn parse_args() -> (PathBuf, Option<String>, bool, bool) {
    let mut out = PathBuf::from("target/sss_mni_rayleigh");
    let mut only = None;
    let mut sweep = false;
    let mut lcmv = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().unwrap_or_default()),
            "--only" => only = args.next(),
            "--sweep" => sweep = true,
            "--lcmv" => lcmv = true,
            _ => {}
        }
    }
    (out, only, sweep, lcmv)
}

fn selected(only: Option<&str>) -> Result<Vec<&'static Focus>> {
    match only {
        None | Some("all") => Ok(FOCI.iter().collect()),
        Some(key) => {
            let found: Vec<_> = FOCI.iter().filter(|focus| focus.key == key).collect();
            if found.is_empty() {
                bail!("unknown target '{key}'. expected one of vim, cm, vcvs, sgc, nac, vep, acc, all");
            }
            Ok(found)
        }
    }
}

/// Pitch that keeps the first grating lobe out of real space up to `limit_deg`.
///
/// `sin θ = sin θ_s − λ/p ≤ −1` gives `p ≤ λ / (1 + sin θ_s)`. Same rule as
/// `linear_array_neuromodulation`.
fn pitch_m(limit_deg: f64) -> f64 {
    let limit = limit_deg.to_radians();
    (SOUND_SPEED_M_S / FREQUENCY_HZ) / (1.0 + limit.sin())
}

/// One axis of the matrix. Pitch is at most the grating-lobe limit, and the
/// outer edges of the end elements sit on the requested footprint.
struct AxisLayout {
    centres_m: Vec<f64>,
    pitch_m: f64,
    element_m: f64,
}

fn axis_layout(span_m: f64, steer_limit_deg: f64) -> AxisLayout {
    let limit = pitch_m(steer_limit_deg);
    // outline = (n − kerf) · pitch. The smallest n whose pitch is still ≤ limit
    // makes the outer edges land on ±span/2.
    let count = usize::from_truncated((span_m / limit + KERF_FRACTION).ceil());
    let pitch = span_m / (f64::from_count(count) - KERF_FRACTION);
    let element = (1.0 - KERF_FRACTION) * pitch;
    let used = f64::from_count(count - 1) * pitch;
    let origin = -0.5 * used;
    AxisLayout {
        centres_m: (0..count)
            .map(|index| origin + f64::from_count(index) * pitch)
            .collect(),
        pitch_m: pitch,
        element_m: element,
    }
}

fn outline_mm(centres_m: &[f64], element_m: f64) -> f64 {
    let first = centres_m.first().copied().unwrap_or(0.0);
    let last = centres_m.last().copied().unwrap_or(0.0);
    (last - first + element_m) * 1.0e3
}

fn propagation_spec(order: usize) -> Result<RayleighIntegralSpec> {
    let wavenumber = std::f64::consts::TAU * FREQUENCY_HZ / SOUND_SPEED_M_S;
    let db_per_m = ALPHA_DB_CM_MHZ * 100.0 * (FREQUENCY_HZ / 1.0e6);
    let attenuation_np_m = db_per_m / NP_TO_DB;
    RayleighIntegralSpec::new(wavenumber, attenuation_np_m, order, order)
        .map_err(|error| anyhow!("{error:?}"))
}

/// Fill `span_m` with exactly `count` elements. Pitch is the centre spacing,
/// not the grating-lobe limit, so coarse layouts are actually coarse.
fn counted_layout(span_m: f64, count: usize) -> AxisLayout {
    let pitch = span_m / (f64::from_count(count) - KERF_FRACTION);
    let element = (1.0 - KERF_FRACTION) * pitch;
    let used = f64::from_count(count - 1) * pitch;
    let origin = -0.5 * used;
    AxisLayout {
        centres_m: (0..count)
            .map(|index| origin + f64::from_count(index) * pitch)
            .collect(),
        pitch_m: pitch,
        element_m: element,
    }
}

/// Gauss nodes per edge: about eight per wavelength across the element.
fn quadrature_order(element_m: f64) -> usize {
    let per_wavelength = 8.0 * element_m / (SOUND_SPEED_M_S / FREQUENCY_HZ);
    usize::from_truncated(per_wavelength.ceil()).clamp(QUADRATURE_ORDER, 48)
}

/// Ray-only check of coarser matrices inside the 5×25 and 5×30 mm footprints.
fn sweep_layouts() -> Result<()> {
    println!(
        "sweep at {FREQUENCY_HZ:.0} Hz, pose ({:.1}, {:.1}, {:.1}) mm. \
         A win is a ray maximum at the focus and |p| focus > |p| 10 mm back.",
        ARRAY_CENTER_MM[0], ARRAY_CENTER_MM[1], ARRAY_CENTER_MM[2]
    );
    let designs = [
        (2_usize, 8_usize, 25.0_f64),
        (2, 8, 30.0),
        (3, 12, 25.0),
        (3, 12, 30.0),
        (5, 15, 25.0),
        (5, 15, 30.0),
        (11, 55, 25.0),
    ];
    let targets = ["vim", "acc"];
    println!(
        "{:<14} {:>8} {:>8} {:>10} {:>10} {:>8} {:>8} {:>8}",
        "layout", "element", "grating", "focus_Pa", "back_Pa", "ratio", "peak_mm", "focus_mm"
    );
    for (n_lr, n_ap, ap_mm) in designs {
        let lr = counted_layout(APERTURE_LR_MM * 1.0e-3, n_lr);
        let ap = counted_layout(ap_mm * 1.0e-3, n_ap);
        let order = quadrature_order(lr.element_m.max(ap.element_m));
        let spec = propagation_spec(order)?;
        let grating = grating_free_deg(lr.pitch_m.max(ap.pitch_m));
        for key in targets {
            let focus = FOCI.iter().find(|item| item.key == key).unwrap();
            let metrics = ray_metrics(focus, &lr, &ap, &spec)?;
            let ratio = metrics.focus_pa / metrics.back_pa.max(1.0);
            let at_focus = (metrics.peak_mm - metrics.focus_distance_mm).abs() < 5.0
                && metrics.focus_pa > metrics.back_pa;
            println!(
                "{n_lr}x{n_ap}@{ap_mm:.0}mm {key:<4} {el:8.2} {grating:>8} {fp:10.0} {bp:10.0} {ratio:8.2} {pm:8.1} {fd:8.1} {mark}",
                el = ap.element_m.max(lr.element_m) * 1.0e3,
                grating = grating,
                fp = metrics.focus_pa,
                bp = metrics.back_pa,
                pm = metrics.peak_mm,
                fd = metrics.focus_distance_mm,
                mark = if at_focus { "WIN" } else { "" }
            );
        }
    }
    Ok(())
}

struct RayMetrics {
    focus_pa: f32,
    back_pa: f32,
    peak_mm: f64,
    focus_distance_mm: f64,
}

fn ray_metrics(
    focus: &Focus,
    lr: &AxisLayout,
    ap: &AxisLayout,
    spec: &RayleighIntegralSpec,
) -> Result<RayMetrics> {
    let elements = apertures(lr, ap, mm_to_m(focus.mni_mm))?;
    let toward = unit(sub(focus.mni_mm, ARRAY_CENTER_MM));
    let focus_distance_mm = distance_mm(ARRAY_CENTER_MM, focus.mni_mm);
    let mut stations = Vec::new();
    let mut s = STANDOFF_MM;
    while s <= focus_distance_mm + PAST_FOCUS_MM {
        stations.push(s);
        s += SPACING_MM;
    }
    let back_s = focus_distance_mm - 10.0;
    stations.push(focus_distance_mm);
    stations.push(back_s);
    let points: Vec<[f64; 3]> = stations
        .iter()
        .map(|station| mm_to_m(add_mm(ARRAY_CENTER_MM, scale(toward, *station))))
        .collect();
    let amplitudes = rayleigh_parallel(&points, &elements, spec)?;
    let mut peak_pa = 0.0_f32;
    let mut peak_mm = stations[0];
    for (station, amplitude) in stations.iter().zip(&amplitudes) {
        if *amplitude > peak_pa {
            peak_pa = *amplitude;
            peak_mm = *station;
        }
    }
    let focus_pa = amplitudes[amplitudes.len() - 2];
    let back_pa = amplitudes[amplitudes.len() - 1];
    Ok(RayMetrics {
        focus_pa,
        back_pa,
        peak_mm,
        focus_distance_mm,
    })
}

/// Largest steer, in degrees, with the first grating lobe still out of real space.
/// `broadside` means a lobe exists even when the beam is not steered.
fn grating_free_deg(pitch_m: f64) -> String {
    let wavelength = SOUND_SPEED_M_S / FREQUENCY_HZ;
    let sine = wavelength / pitch_m - 1.0;
    if sine >= 1.0 {
        "90".to_owned()
    } else if sine <= 0.0 {
        "broadside".to_owned()
    } else {
        format!("{:.0}", sine.asin().to_degrees())
    }
}

fn apertures(lr: &AxisLayout, ap: &AxisLayout, focus_m: [f64; 3]) -> Result<Vec<PlanarAperture>> {
    let centre = mm_to_m(ARRAY_CENTER_MM);
    let mut distances = Vec::with_capacity(lr.centres_m.len() * ap.centres_m.len());
    for &x in &lr.centres_m {
        for &y in &ap.centres_m {
            distances.push(distance([centre[0] + x, centre[1] + y, centre[2]], focus_m));
        }
    }
    let farthest = distances.iter().copied().fold(0.0_f64, f64::max);
    let omega = std::f64::consts::TAU * FREQUENCY_HZ;
    let mut elements = Vec::with_capacity(distances.len());
    for (index, &x) in lr.centres_m.iter().enumerate() {
        for (inner, &y) in ap.centres_m.iter().enumerate() {
            let tau = (farthest - distances[index * ap.centres_m.len() + inner]) / SOUND_SPEED_M_S;
            // Drive sin(ω(t − τ)) under the kernel's e^{−iωt} convention is a
            // phasor proportional to e^{+iωτ}. The shared factor of i is dropped;
            // it does not change |p|. Same convention as the linear-array oracle.
            elements.push(
                PlanarAperture::oriented(
                    [centre[0] + x, centre[1] + y, centre[2]],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                    PlanarApertureShape::Rectangle {
                        // Width is along the first axis, which is anterior (+y).
                        width_m: ap.element_m,
                        height_m: lr.element_m,
                    },
                    Complex64::from_polar(SURFACE_PRESSURE_PA, omega * tau),
                )
                .map_err(|error| anyhow!("{error:?}"))?,
            );
        }
    }
    Ok(elements)
}

fn propagate(
    focus: &Focus,
    lr: &AxisLayout,
    ap: &AxisLayout,
    spec: &RayleighIntegralSpec,
) -> Result<Vec<f32>> {
    let focus_m = mm_to_m(focus.mni_mm);
    let elements = apertures(lr, ap, focus_m)?;
    let (indices, points) = beam_samples(focus.mni_mm);
    println!(
        "  {} elements, {} template voxels inside the {:.0} mm beam mask",
        elements.len(),
        points.len(),
        BEAM_RADIUS_MM
    );
    let amplitudes = rayleigh_parallel(&points, &elements, spec)?;
    let mut volume = vec![0.0_f32; SHAPE[0] * SHAPE[1] * SHAPE[2]];
    for (index, amplitude) in indices.into_iter().zip(amplitudes) {
        volume[index] = amplitude;
    }
    Ok(volume)
}

/// Voxel centres within [`BEAM_RADIUS_MM`] of the segment from 3 mm in front
/// of the array to 12 mm past the focus, and in the forward half-space.
fn beam_samples(focus_mm: [f64; 3]) -> (Vec<usize>, Vec<[f64; 3]>) {
    let start = add_mm(
        ARRAY_CENTER_MM,
        scale(unit(sub(focus_mm, ARRAY_CENTER_MM)), STANDOFF_MM),
    );
    let end = add_mm(
        focus_mm,
        scale(unit(sub(focus_mm, ARRAY_CENTER_MM)), PAST_FOCUS_MM),
    );
    let segment = sub(end, start);
    let segment_sq = dot(segment, segment);
    let radius_sq = BEAM_RADIUS_MM * BEAM_RADIUS_MM;
    let mut indices = Vec::new();
    let mut points = Vec::new();
    for k in 0..SHAPE[2] {
        let z = ORIGIN_MM[2] + SPACING_MM * f64::from_count(k);
        for j in 0..SHAPE[1] {
            let y = ORIGIN_MM[1] + SPACING_MM * f64::from_count(j);
            for i in 0..SHAPE[0] {
                let x = ORIGIN_MM[0] + SPACING_MM * f64::from_count(i);
                let point = [x, y, z];
                // Normal (0, 0, −1): forward is decreasing z, past the standoff.
                if ARRAY_CENTER_MM[2] - z < STANDOFF_MM {
                    continue;
                }
                let offset = sub(point, start);
                let t = (dot(offset, segment) / segment_sq).clamp(0.0, 1.0);
                let closest = add_mm(start, scale(segment, t));
                if dot(sub(point, closest), sub(point, closest)) <= radius_sq {
                    indices.push(linear_index(i, j, k));
                    points.push(mm_to_m(point));
                }
            }
        }
    }
    (indices, points)
}

fn rayleigh_parallel(
    points: &[[f64; 3]],
    apertures: &[PlanarAperture],
    spec: &RayleighIntegralSpec,
) -> Result<Vec<f32>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let chunk = points.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for piece in points.chunks(chunk) {
            let spec = spec.clone();
            handles.push(scope.spawn(move || {
                rayleigh_pressure(piece, apertures, &spec).map_err(|error| anyhow!("{error:?}"))
            }));
        }
        let mut amplitudes = Vec::with_capacity(points.len());
        for handle in handles {
            let part = handle
                .join()
                .map_err(|_| anyhow!("Rayleigh worker panicked"))??;
            amplitudes.extend(part.into_iter().map(|value| value.norm() as f32));
        }
        Ok(amplitudes)
    })
}

fn write_template_nifti(path: &Path, volume: &[f32]) -> Result<()> {
    let expected = SHAPE[0] * SHAPE[1] * SHAPE[2];
    if volume.len() != expected {
        bail!("volume length {} != template {}", volume.len(), expected);
    }
    let mut header = [0_u8; 352];
    put_i32(&mut header, 0, 348);
    header[38] = b'r';
    put_i16(&mut header, 40, 3);
    put_i16(&mut header, 42, i16::try_from(SHAPE[0]).unwrap());
    put_i16(&mut header, 44, i16::try_from(SHAPE[1]).unwrap());
    put_i16(&mut header, 46, i16::try_from(SHAPE[2]).unwrap());
    put_i16(&mut header, 48, 1);
    put_i16(&mut header, 50, 1);
    put_i16(&mut header, 52, 1);
    put_i16(&mut header, 54, 1);
    // DT_FLOAT32 = 16, 32 bits. scl_slope 1 stores pascals as written.
    put_i16(&mut header, 70, 16);
    put_i16(&mut header, 72, 32);
    put_f32(&mut header, 76, 1.0);
    put_f32(&mut header, 80, f32_mm(SPACING_MM));
    put_f32(&mut header, 84, f32_mm(SPACING_MM));
    put_f32(&mut header, 88, f32_mm(SPACING_MM));
    put_f32(&mut header, 108, 352.0);
    put_f32(&mut header, 112, 1.0);
    header[123] = 10; // millimetres and seconds, same xyzt_units as 3d.nii.gz
    let descrip = b"SSS array Rayleigh |p| Pa, homogeneous brain";
    header[148..148 + descrip.len()].copy_from_slice(descrip);
    // qform unused. sform code 4 is NIFTI_XFORM_MNI_152, matching 3d.nii.gz.
    put_i16(&mut header, 252, 0);
    put_i16(&mut header, 254, 4);
    write_srow(
        &mut header,
        280,
        [f32_mm(SPACING_MM), 0.0, 0.0, f32_mm(ORIGIN_MM[0])],
    );
    write_srow(
        &mut header,
        296,
        [0.0, f32_mm(SPACING_MM), 0.0, f32_mm(ORIGIN_MM[1])],
    );
    write_srow(
        &mut header,
        312,
        [0.0, 0.0, f32_mm(SPACING_MM), f32_mm(ORIGIN_MM[2])],
    );
    header[344..348].copy_from_slice(b"n+1\0");

    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut encoder = GzEncoder::new(file, Compression::new(1));
    encoder.write_all(&header)?;
    let mut bytes = [0_u8; 4096];
    for chunk in volume.chunks(1024) {
        let n = chunk.len() * 4;
        for (index, value) in chunk.iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        encoder.write_all(&bytes[..n])?;
    }
    encoder.finish()?;
    Ok(())
}

fn check_header(path: &Path) -> Result<()> {
    let mut decoder = GzDecoder::new(File::open(path)?);
    let mut header = [0_u8; 348];
    decoder.read_exact(&mut header)?;
    let dim = [
        i16::from_le_bytes(header[42..44].try_into().unwrap()),
        i16::from_le_bytes(header[44..46].try_into().unwrap()),
        i16::from_le_bytes(header[46..48].try_into().unwrap()),
    ];
    if dim != [394, 466, 378] {
        bail!("shape {dim:?} is not 394×466×378");
    }
    let qform = i16::from_le_bytes(header[252..254].try_into().unwrap());
    let sform = i16::from_le_bytes(header[254..256].try_into().unwrap());
    if qform != 0 || sform != 4 {
        bail!("qform {qform} sform {sform}, expected 0 and 4");
    }
    let srow = read_srows(&header);
    let expected = [
        [0.5, 0.0, 0.0, -98.0],
        [0.0, 0.5, 0.0, -134.0],
        [0.0, 0.0, 0.5, -72.0],
    ];
    for (row, want) in srow.iter().zip(expected) {
        for (got, want) in row.iter().zip(want) {
            if (got - want).abs() > 1.0e-4 {
                bail!("sform row {row:?} != {want:?}");
            }
        }
    }
    Ok(())
}

fn read_srows(header: &[u8]) -> [[f32; 4]; 3] {
    let mut rows = [[0.0_f32; 4]; 3];
    for (row, start) in rows.iter_mut().zip([280, 296, 312]) {
        for (col, offset) in row.iter_mut().zip(0..4) {
            let at = start + offset * 4;
            *col = f32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        }
    }
    rows
}

fn sample_mm(volume: &[f32], mni_mm: [f64; 3]) -> f32 {
    let index = voxel_index(mni_mm);
    volume[linear_index(index[0], index[1], index[2])]
}

fn voxel_index(mni_mm: [f64; 3]) -> [usize; 3] {
    let mut index = [0_usize; 3];
    for axis in 0..3 {
        let raw = ((mni_mm[axis] - ORIGIN_MM[axis]) / SPACING_MM).round();
        index[axis] = usize::from_truncated(raw.clamp(0.0, f64::from_count(SHAPE[axis] - 1)));
    }
    index
}

fn linear_index(i: usize, j: usize, k: usize) -> usize {
    i + SHAPE[0] * (j + SHAPE[1] * k)
}

fn mm_to_m(point: [f64; 3]) -> [f64; 3] {
    [point[0] * 1.0e-3, point[1] * 1.0e-3, point[2] * 1.0e-3]
}

fn add_mm(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(vector: [f64; 3]) -> [f64; 3] {
    let norm = dot(vector, vector).sqrt();
    scale(vector, 1.0 / norm)
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

fn steer_from_inferior_deg(array_mm: [f64; 3], focus_mm: [f64; 3]) -> f64 {
    let delta = sub(focus_mm, array_mm);
    let lateral = delta[0].hypot(delta[1]);
    let depth = -delta[2];
    lateral.atan2(depth).to_degrees()
}

/// A point `distance_mm` from the focus, back toward the array.
fn back_toward_array(focus_mm: [f64; 3], distance_mm: f64) -> [f64; 3] {
    let toward_array = unit(sub(ARRAY_CENTER_MM, focus_mm));
    add_mm(focus_mm, scale(toward_array, distance_mm))
}

/// Strongest voxel on the ray from the array through the focus, and its
/// distance from the array in millimetres.
fn ray_peak(volume: &[f32], focus_mm: [f64; 3]) -> (f32, f64) {
    let toward_focus = unit(sub(focus_mm, ARRAY_CENTER_MM));
    let reach = distance_mm(ARRAY_CENTER_MM, focus_mm) + PAST_FOCUS_MM;
    let mut best = 0.0_f32;
    let mut best_s = STANDOFF_MM;
    let mut s = STANDOFF_MM;
    while s <= reach {
        let value = sample_mm(volume, add_mm(ARRAY_CENTER_MM, scale(toward_focus, s)));
        if value > best {
            best = value;
            best_s = s;
        }
        s += SPACING_MM;
    }
    (best, best_s)
}

fn distance_mm(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

/// Diagonal load on the LCMV Gram matrix, as a fraction of its mean eigenvalue.
/// Same `5e-3` factor as the 3-axis solve.
const LCMV_LOAD: f64 = 5.0e-3;
/// Focal-plane samples outside this radius are the published sidelobe penalty.
const LCMV_GUARD_MM: f64 = 3.0;

/// Rebuild the 3-axis operator with [`rayleigh_pressure`] and compare two penalties.
///
/// `focal` is the published solve: one focus constraint, penalty on the focal
/// plane outside [`LCMV_GUARD_MM`]. `axial` adds the ray from the standoff to
/// 8 mm short of the focus, which is the ridge that solve was supposed to hold
/// down and did not include.
fn lcmv_study() -> Result<()> {
    println!(
        "LCMV at {FREQUENCY_HZ:.0} Hz, pose ({:.1}, {:.1}, {:.1}) mm, footprint {APERTURE_LR_MM:.0}×{APERTURE_AP_MM:.0} mm.",
        ARRAY_CENTER_MM[0], ARRAY_CENTER_MM[1], ARRAY_CENTER_MM[2]
    );
    println!(
        "Operator is rayleigh_pressure, one column per element at 1 Pa. Drives are then scaled so the hottest element is {SURFACE_PRESSURE_PA:.0} Pa."
    );
    let steer_limit = steer_limit_deg();
    let lr = axis_layout(APERTURE_LR_MM * 1.0e-3, steer_limit);
    let ap = axis_layout(APERTURE_AP_MM * 1.0e-3, steer_limit);
    let spec = propagation_spec(QUADRATURE_ORDER)?;
    println!(
        "{:<10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "drive", "focus", "back", "ratio", "peak_mm", "pk/foc", "near3mm", "fwhm_a", "fwhm_b"
    );
    for focus in FOCI {
        let started = Instant::now();
        let grid = lcmv_grid(focus.mni_mm);
        let columns = element_columns(&grid.points_m, &lr, &ap, &spec)?;
        let das = geometric_weights(&lr, &ap, mm_to_m(focus.mni_mm));
        let focal = lcmv_weights(&columns, grid.focus_index, &grid.penalty_focal)?;
        let mut both = grid.penalty_focal.clone();
        both.extend_from_slice(&grid.penalty_axial);
        let axial = lcmv_weights(&columns, grid.focus_index, &both)?;
        let mut sheet = both.clone();
        sheet.extend(grid.near_index..grid.near_index + grid.near_count);
        let sheet_weights = lcmv_weights(&columns, grid.focus_index, &sheet)?;
        let peak = volume_peak(focus.mni_mm, &lr, &ap, &spec, &scale_drive(&sheet_weights))?;
        println!(
            "  {key} sheet volume max {pa:.0} Pa at ({x:.1}, {y:.1}, {z:.1}) mm, {along:.1} mm along the ray, {off:.1} mm off it",
            key = focus.key,
            pa = peak.pressure_pa,
            x = peak.mni_mm[0],
            y = peak.mni_mm[1],
            z = peak.mni_mm[2],
            along = peak.along_mm,
            off = peak.off_mm,
        );
        for (label, weights) in [
            ("das", das),
            ("focal", focal),
            ("axial", axial),
            ("sheet", sheet_weights),
        ] {
            let field = apply_weights(&columns, &scale_drive(&weights));
            let (focus_pa, back_pa, peak_pa, peak_mm) = ray_summary(&grid, &field);
            let width_a = half_width_mm(
                &grid.lateral_mm,
                &field[grid.lat_a..grid.lat_a + grid.lateral_mm.len()],
            );
            let width_b = half_width_mm(
                &grid.lateral_mm,
                &field[grid.lat_b..grid.lat_b + grid.lateral_mm.len()],
            );
            let near_pa = field[grid.near_index..grid.near_index + grid.near_count]
                .iter()
                .copied()
                .fold(0.0, f64::max);
            println!(
                "{key:<4} {label:<6} {focus_pa:8.0} {back_pa:8.0} {ratio:8.2} {peak_mm:8.1} {over:8.1} {near_pa:8.0} {width_a:>8} {width_b:>8}",
                key = focus.key,
                ratio = focus_pa / back_pa.max(1.0),
                over = peak_pa / focus_pa.max(1.0),
            );
        }
        if focus.key == "vim" || focus.key == "acc" {
            let field = apply_weights(
                &columns,
                &scale_drive(&geometric_weights(&lr, &ap, mm_to_m(focus.mni_mm))),
            );
            print_profile(focus.key, &grid, &field);
        }
        println!(
            "  {key} operator {n} elements × {p} points in {secs:.1}s",
            key = focus.key,
            n = columns.len(),
            p = grid.points_m.len(),
            secs = started.elapsed().as_secs_f64()
        );
    }
    println!(
        "fwhm_a is the half-maximum width along the aperture long axis. fwhm_b is the other cut through the focus."
    );
    Ok(())
}

struct LcmvGrid {
    points_m: Vec<[f64; 3]>,
    focus_index: usize,
    focus_distance_mm: f64,
    ray_stations_mm: Vec<f64>,
    ray_index: usize,
    lat_a: usize,
    lat_b: usize,
    lateral_mm: Vec<f64>,
    penalty_focal: Vec<usize>,
    penalty_axial: Vec<usize>,
    near_index: usize,
    near_count: usize,
}

fn lcmv_grid(focus_mm: [f64; 3]) -> LcmvGrid {
    let toward = unit(sub(focus_mm, ARRAY_CENTER_MM));
    let distance = distance_mm(ARRAY_CENTER_MM, focus_mm);
    let seed = if toward[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let axis_a = unit(cross(toward, seed));
    let axis_b = cross(toward, axis_a);
    let mut points_m = vec![mm_to_m(focus_mm)];
    let mut ray_stations_mm = Vec::new();
    let mut penalty_axial = Vec::new();
    let mut station = STANDOFF_MM;
    while station <= distance + PAST_FOCUS_MM {
        ray_stations_mm.push(station);
        if (STANDOFF_MM..=distance - 8.0).contains(&station) {
            penalty_axial.push(points_m.len());
        }
        points_m.push(mm_to_m(add_mm(ARRAY_CENTER_MM, scale(toward, station))));
        station += SPACING_MM;
    }
    let ray_index = 1;
    let mut lateral_mm = Vec::new();
    let mut offset = -20.0;
    while offset <= 20.0 {
        lateral_mm.push(offset);
        offset += SPACING_MM;
    }
    let lat_a = points_m.len();
    for &offset in &lateral_mm {
        points_m.push(mm_to_m(add_mm(focus_mm, scale(axis_a, offset))));
    }
    let lat_b = points_m.len();
    for &offset in &lateral_mm {
        points_m.push(mm_to_m(add_mm(focus_mm, scale(axis_b, offset))));
    }
    let mut penalty_focal = Vec::new();
    let mut u = -12.0_f64;
    while u <= 12.0 {
        let mut v = -12.0_f64;
        while v <= 12.0 {
            if u.hypot(v) > LCMV_GUARD_MM {
                penalty_focal.push(points_m.len());
                points_m.push(mm_to_m(add_mm(
                    focus_mm,
                    add_mm(scale(axis_a, u), scale(axis_b, v)),
                )));
            }
            v += 2.0;
        }
        u += 2.0;
    }
    // Sheet 3 mm in front of the baffle, covering the footprint. A ray null
    // can hide a ridge beside the axis; this sheet is that ridge.
    let near_index = points_m.len();
    let mut near_count = 0_usize;
    let mut x = -6.0_f64;
    while x <= 6.0 {
        let mut y = -20.0_f64;
        while y <= 20.0 {
            points_m.push(mm_to_m([
                ARRAY_CENTER_MM[0] + x,
                ARRAY_CENTER_MM[1] + y,
                ARRAY_CENTER_MM[2] - STANDOFF_MM,
            ]));
            near_count += 1;
            y += 1.0;
        }
        x += 1.0;
    }
    LcmvGrid {
        points_m,
        focus_index: 0,
        focus_distance_mm: distance,
        ray_stations_mm,
        ray_index,
        lat_a,
        lat_b,
        lateral_mm,
        penalty_focal,
        penalty_axial,
        near_index,
        near_count,
    }
}

fn element_columns(
    points: &[[f64; 3]],
    lr: &AxisLayout,
    ap: &AxisLayout,
    spec: &RayleighIntegralSpec,
) -> Result<Vec<Vec<Complex64>>> {
    let count = lr.centres_m.len() * ap.centres_m.len();
    let mut columns = vec![Vec::new(); count];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(count);
    let chunk = count.div_ceil(workers);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for (worker, slice) in columns.chunks_mut(chunk).enumerate() {
            let start = worker * chunk;
            let spec = spec.clone();
            handles.push(scope.spawn(move || -> Result<()> {
                for (offset, column) in slice.iter_mut().enumerate() {
                    let aperture = unit_element(lr, ap, start + offset)?;
                    *column = rayleigh_pressure(points, &[aperture], &spec)
                        .map_err(|error| anyhow!("{error:?}"))?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow!("Rayleigh worker panicked"))??;
        }
        Ok(())
    })?;
    Ok(columns)
}

fn unit_element(lr: &AxisLayout, ap: &AxisLayout, index: usize) -> Result<PlanarAperture> {
    let n_ap = ap.centres_m.len();
    let centre = mm_to_m(ARRAY_CENTER_MM);
    PlanarAperture::oriented(
        [
            centre[0] + lr.centres_m[index / n_ap],
            centre[1] + ap.centres_m[index % n_ap],
            centre[2],
        ],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        PlanarApertureShape::Rectangle {
            width_m: ap.element_m,
            height_m: lr.element_m,
        },
        Complex64::new(1.0, 0.0),
    )
    .map_err(|error| anyhow!("{error:?}"))
}

fn geometric_weights(lr: &AxisLayout, ap: &AxisLayout, focus_m: [f64; 3]) -> Vec<Complex64> {
    let centre = mm_to_m(ARRAY_CENTER_MM);
    let wavenumber = std::f64::consts::TAU * FREQUENCY_HZ / SOUND_SPEED_M_S;
    let mut distances = Vec::new();
    for &x in &lr.centres_m {
        for &y in &ap.centres_m {
            distances.push(distance([centre[0] + x, centre[1] + y, centre[2]], focus_m));
        }
    }
    let farthest = distances.iter().copied().fold(0.0, f64::max);
    distances
        .into_iter()
        .map(|range| Complex64::from_polar(1.0, wavenumber * (farthest - range)))
        .collect()
}

/// Minimum-variance weights with `columns[e][focus] · w = 1`.
///
/// `R` is the Gram matrix of the penalty rows, loaded by [`LCMV_LOAD`]. The
/// constraint column is the conjugate of the focus row, so the physical
/// pressure at the focus — not its matched-filter inner product — equals 1
/// before [`scale_drive`].
fn lcmv_weights(
    columns: &[Vec<Complex64>],
    focus: usize,
    penalty: &[usize],
) -> Result<Vec<Complex64>> {
    let n = columns.len();
    let mut gram = vec![Complex64::new(0.0, 0.0); n * n];
    for &point in penalty {
        for row in 0..n {
            let sample = columns[row][point];
            for col in 0..=row {
                gram[row * n + col] += sample.conj() * columns[col][point];
            }
        }
    }
    let scale = 1.0 / f64::from_count(penalty.len().max(1));
    let mut trace = 0.0;
    for index in 0..n {
        gram[index * n + index] *= Complex64::new(scale, 0.0);
        trace += gram[index * n + index].re;
        for col in 0..index {
            gram[index * n + col] *= Complex64::new(scale, 0.0);
            gram[col * n + index] = gram[index * n + col].conj();
        }
    }
    let load = LCMV_LOAD * trace / f64::from_count(n);
    for index in 0..n {
        gram[index * n + index] += Complex64::new(load, 0.0);
    }
    let mut steering = vec![Complex64::new(0.0, 0.0); n];
    for (element, column) in columns.iter().enumerate() {
        steering[element] = column[focus].conj();
    }
    let solved = solve_hermitian(&gram, &steering, n)?;
    let mut gain = Complex64::new(0.0, 0.0);
    for (element, &weight) in solved.iter().enumerate() {
        gain += columns[element][focus] * weight;
    }
    if gain.norm() < 1.0e-30 {
        bail!("LCMV focus constraint has no transfer");
    }
    Ok(solved.into_iter().map(|weight| weight / gain).collect())
}

fn scale_drive(weights: &[Complex64]) -> Vec<Complex64> {
    let peak = weights
        .iter()
        .map(|weight| weight.norm())
        .fold(0.0, f64::max);
    let scale = SURFACE_PRESSURE_PA / peak.max(1.0e-30);
    weights
        .iter()
        .map(|weight| Complex64::new(weight.re * scale, weight.im * scale))
        .collect()
}

fn apply_weights(columns: &[Vec<Complex64>], weights: &[Complex64]) -> Vec<f64> {
    let n_points = columns.first().map(Vec::len).unwrap_or(0);
    let mut total = vec![Complex64::new(0.0, 0.0); n_points];
    for (column, &weight) in columns.iter().zip(weights) {
        for (sum, &response) in total.iter_mut().zip(column) {
            *sum += response * weight;
        }
    }
    total.into_iter().map(|value| value.norm()).collect()
}

fn ray_summary(grid: &LcmvGrid, field: &[f64]) -> (f64, f64, f64, f64) {
    let focus_pa = field[grid.focus_index];
    let mut peak_pa = 0.0;
    let mut peak_mm = grid.ray_stations_mm[0];
    let mut back_pa = focus_pa;
    let mut back_gap = f64::MAX;
    let focus_mm = grid.focus_distance_mm;
    for (offset, &station) in grid.ray_stations_mm.iter().enumerate() {
        let value = field[grid.ray_index + offset];
        if value > peak_pa {
            peak_pa = value;
            peak_mm = station;
        }
        let gap = (station - (focus_mm - 10.0)).abs();
        if gap < back_gap {
            back_gap = gap;
            back_pa = value;
        }
    }
    (focus_pa, back_pa, peak_pa, peak_mm)
}

fn print_profile(key: &str, grid: &LcmvGrid, field: &[f64]) {
    println!("  {key} geometric-delay |p| along the ray, kPa");
    for (offset, &station) in grid.ray_stations_mm.iter().enumerate() {
        if (station - station.round()).abs() > 0.2 || station.round() as i64 % 5 != 0 {
            continue;
        }
        println!(
            "  {station:6.0} mm  {kpa:7.2}",
            kpa = field[grid.ray_index + offset] / 1.0e3
        );
    }
}

fn half_width_mm(offsets_mm: &[f64], samples: &[f64]) -> String {
    let peak = samples.iter().copied().fold(0.0, f64::max);
    if peak <= 0.0 {
        return "none".to_owned();
    }
    let half = 0.5 * peak;
    let mut first = None;
    let mut last = 0.0;
    for (&offset, &value) in offsets_mm.iter().zip(samples) {
        if value >= half {
            first.get_or_insert(offset);
            last = offset;
        }
    }
    let Some(start) = first else {
        return "none".to_owned();
    };
    if samples.first().copied().unwrap_or(0.0) >= half
        || samples.last().copied().unwrap_or(0.0) >= half
    {
        format!(">{:.0}", last - start)
    } else {
        format!("{:.1}", last - start)
    }
}

/// Cholesky solve of a Hermitian positive-definite system stored row-major.
fn solve_hermitian(matrix: &[Complex64], rhs: &[Complex64], n: usize) -> Result<Vec<Complex64>> {
    let mut factor = matrix.to_vec();
    for col in 0..n {
        let mut diagonal = factor[col * n + col];
        for k in 0..col {
            diagonal -= factor[col * n + k] * factor[col * n + k].conj();
        }
        if diagonal.re <= 0.0 || !diagonal.re.is_finite() {
            bail!("LCMV Gram matrix is not positive definite");
        }
        let root = diagonal.re.sqrt();
        factor[col * n + col] = Complex64::new(root, 0.0);
        for row in col + 1..n {
            let mut value = factor[row * n + col];
            for k in 0..col {
                value -= factor[row * n + k] * factor[col * n + k].conj();
            }
            factor[row * n + col] = value / root;
        }
    }
    let mut forward = vec![Complex64::new(0.0, 0.0); n];
    for row in 0..n {
        let mut value = rhs[row];
        for col in 0..row {
            value -= factor[row * n + col] * forward[col];
        }
        forward[row] = value / factor[row * n + row].re;
    }
    let mut solution = vec![Complex64::new(0.0, 0.0); n];
    for row in (0..n).rev() {
        let mut value = forward[row];
        for col in row + 1..n {
            value -= factor[col * n + row].conj() * solution[col];
        }
        solution[row] = value / factor[row * n + row].re;
    }
    Ok(solution)
}

struct VolumePeak {
    pressure_pa: f64,
    mni_mm: [f64; 3],
    along_mm: f64,
    off_mm: f64,
}

/// Coarse beam volume: every 4 mm along the ray and on a ±12 mm cross, from the
/// standoff to 8 mm past the focus. This is where a ray-only null can hide.
fn volume_peak(
    focus_mm: [f64; 3],
    lr: &AxisLayout,
    ap: &AxisLayout,
    spec: &RayleighIntegralSpec,
    weights: &[Complex64],
) -> Result<VolumePeak> {
    let toward = unit(sub(focus_mm, ARRAY_CENTER_MM));
    let distance = distance_mm(ARRAY_CENTER_MM, focus_mm);
    let seed = if toward[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let axis_a = unit(cross(toward, seed));
    let axis_b = cross(toward, axis_a);
    let mut points_mm = Vec::new();
    let mut station = STANDOFF_MM;
    while station <= distance + 8.0 {
        let mut u = -12.0_f64;
        while u <= 12.0 {
            let mut v = -12.0_f64;
            while v <= 12.0 {
                points_mm.push(add_mm(
                    add_mm(ARRAY_CENTER_MM, scale(toward, station)),
                    add_mm(scale(axis_a, u), scale(axis_b, v)),
                ));
                v += 4.0;
            }
            u += 4.0;
        }
        station += 4.0;
    }
    let points_m: Vec<[f64; 3]> = points_mm.iter().copied().map(mm_to_m).collect();
    let elements = weighted_apertures(lr, ap, weights)?;
    let pressure =
        rayleigh_pressure(&points_m, &elements, spec).map_err(|error| anyhow!("{error:?}"))?;
    let mut best = 0.0_f64;
    let mut best_mm = points_mm[0];
    for (point, value) in points_mm.iter().zip(pressure) {
        if value.norm() > best {
            best = value.norm();
            best_mm = *point;
        }
    }
    let offset = sub(best_mm, ARRAY_CENTER_MM);
    let along = dot(offset, toward);
    let lateral = sub(offset, scale(toward, along));
    Ok(VolumePeak {
        pressure_pa: best,
        mni_mm: best_mm,
        along_mm: along,
        off_mm: dot(lateral, lateral).sqrt(),
    })
}

fn weighted_apertures(
    lr: &AxisLayout,
    ap: &AxisLayout,
    weights: &[Complex64],
) -> Result<Vec<PlanarAperture>> {
    let centre = mm_to_m(ARRAY_CENTER_MM);
    let mut elements = Vec::with_capacity(weights.len());
    for (index, &weight) in weights.iter().enumerate() {
        let n_ap = ap.centres_m.len();
        elements.push(
            PlanarAperture::oriented(
                [
                    centre[0] + lr.centres_m[index / n_ap],
                    centre[1] + ap.centres_m[index % n_ap],
                    centre[2],
                ],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                PlanarApertureShape::Rectangle {
                    width_m: ap.element_m,
                    height_m: lr.element_m,
                },
                weight,
            )
            .map_err(|error| anyhow!("{error:?}"))?,
        );
    }
    Ok(elements)
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn write_record(
    path: &Path,
    focus: &Focus,
    lr: &AxisLayout,
    ap: &AxisLayout,
    steer_deg: f64,
    steer_limit_deg: f64,
    focus_pa: f32,
    back_pa: f32,
    ray_peak_pa: f32,
    ray_peak_mm: f64,
) -> Result<()> {
    let brighter = f64::from(focus_pa) > f64::from(back_pa);
    let text = format!(
        "{{\n\
         \"frequency_hz\": {FREQUENCY_HZ},\n\
         \"element_count_lr\": {nlr},\n\
         \"element_count_ap\": {nap},\n\
         \"pitch_mm_lr\": {plr:.4},\n\
         \"pitch_mm_ap\": {pap:.4},\n\
         \"footprint_mm_lr\": {APERTURE_LR_MM},\n\
         \"footprint_mm_ap\": {APERTURE_AP_MM},\n\
         \"pose_mm\": [{x:.1}, {y:.1}, {z:.1}],\n\
         \"normal\": [0, 0, -1],\n\
         \"sound_speed_m_s\": {SOUND_SPEED_M_S},\n\
         \"absorption_db_per_cm_per_mhz\": {ALPHA_DB_CM_MHZ},\n\
         \"absorption_exponent\": 1.0,\n\
         \"surface_pressure_pa\": {SURFACE_PRESSURE_PA},\n\
         \"focus_mm\": [{fx:.2}, {fy:.2}, {fz:.2}],\n\
         \"citation\": \"{citation}\",\n\
         \"steering_deg\": {steer_deg:.2},\n\
         \"grating_lobe_free_deg\": {steer_limit_deg:.2},\n\
         \"grating_lobe_in_field\": {flag},\n\
         \"peak_pa_at_focus\": {focus_pa:.1},\n\
         \"peak_pa_10mm_back\": {back_pa:.1},\n\
         \"focus_brighter_than_10mm_back\": {brighter},\n\
         \"ray_peak_pa\": {ray_peak_pa:.1},\n\
         \"ray_peak_distance_mm\": {ray_peak_mm:.1},\n\
         \"note\": \"Geometric delays on a 5 mm elevation at 2 MHz do not put the peak on a focus 70-100 mm away. The ray maximum stays near the array.\"\n\
         }}\n",
        nlr = lr.centres_m.len(),
        nap = ap.centres_m.len(),
        plr = lr.pitch_m * 1.0e3,
        pap = ap.pitch_m * 1.0e3,
        x = ARRAY_CENTER_MM[0],
        y = ARRAY_CENTER_MM[1],
        z = ARRAY_CENTER_MM[2],
        fx = focus.mni_mm[0],
        fy = focus.mni_mm[1],
        fz = focus.mni_mm[2],
        citation = focus.citation,
        flag = steer_deg > steer_limit_deg,
    );
    fs::write(path, text).with_context(|| format!("write {}", path.display()))
}

fn f32_mm(value: f64) -> f32 {
    value as f32
}

fn put_i16(buf: &mut [u8], offset: usize, value: i16) {
    buf[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_i32(buf: &mut [u8], offset: usize, value: i32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(buf: &mut [u8], offset: usize, value: f32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_srow(buf: &mut [u8], offset: usize, row: [f32; 4]) {
    for (index, value) in row.iter().enumerate() {
        put_f32(buf, offset + index * 4, *value);
    }
}
