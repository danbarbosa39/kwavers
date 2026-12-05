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
//! A 5 mm elevation will not make a tight spot at these depths. At 2 MHz the
//! elevation focal width is on the order of λ·z/D ≈ 15 mm at 9 cm, so the
//! field stays broad in the left–right direction. The 25 mm length can focus
//! in the anterior–posterior direction.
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
//! ```
//!
//! `--only` takes `vim`, `cm`, `vcvs`, `sgc`, `nac`, `vep`, `acc`, or `all`.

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

/// Drive frequency, hertz. Same carrier as `linear_array_neuromodulation`.
const FREQUENCY_HZ: f64 = 2.0e6;
/// Brain sound speed, m/s. `SOUND_SPEED_BRAIN` in `kwavers-core`.
const SOUND_SPEED_M_S: f64 = 1546.0;
/// Gray-matter power-law absorption at 1 MHz, dB/(MHz·cm). Exponent 1.
const ALPHA_DB_CM_MHZ: f64 = 0.7;
/// Uniform surface-pressure amplitude on every element, pascals.
const SURFACE_PRESSURE_PA: f64 = 1.0e5;
/// Kerf as a fraction of pitch, matching the linear-array example.
const KERF_FRACTION: f64 = 0.1;
/// Grating-lobe-free steering limit used to set the pitch, degrees.
const STEER_LIMIT_DEG: f64 = 30.0;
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

/// Array centre, millimetres, on the superior wall of the sinus.
///
/// x = 0 is the requested midline. Reis et al., Surg Neurol Int 6:121 (2015),
/// doi:10.4103/2152-7806.161241, measured a mean sinus width of 6.9 mm halfway
/// from bregma to lambda, often a few millimetres off midline (usually right).
/// Oberman et al., Surg Neurol Int 11:309 (2020), doi:10.25259/SNI_509_2020,
/// measured 7.4 ± 3.2 mm at the same landmark. A 5 mm left–right footprint
/// fits that width. The pose stays on the midline the request asked for.
///
/// y = −20 mm puts the 25 mm length on y ∈ [−32.5, −7.5], over the mid-parietal
/// sinus rather than the narrow frontal end or the torcular.
///
/// z = 93 mm is the roof of the dark gap on the bundled ICBM152 2009c
/// symmetric T1 at (x, y) = (0, −20). That file is
/// `data/mni_icbm152_2009c/.../mni_icbm152_t1_tal_nlin_sym_09c.nii`
/// (1 mm, origin −96, −132, −78). Scaled with the header slope and intercept,
/// brain signal falls off by z ≈ 85 mm, a dark gap (bone, dura, sinus) runs
/// through z ≈ 94 mm, and scalp fat is bright again near z ≈ 97 mm. z = 93 mm
/// is the superior side of that gap. 2009c symmetric is not 2009b asymmetric;
/// the roof on 2009b can differ by a few millimetres. The normal is (0, 0, −1).
const ARRAY_CENTER_MM: [f64; 3] = [0.0, -20.0, 93.0];
/// Anterior–posterior length and left–right width of the footprint, millimetres.
const APERTURE_AP_MM: f64 = 25.0;
const APERTURE_LR_MM: f64 = 5.0;

fn main() -> Result<()> {
    let (out_dir, only) = parse_args();
    fs::create_dir_all(&out_dir)?;
    println!(
        "A 5 mm elevation will not make a tight spot at these depths \
         (λ·z/D is about 15 mm at 9 cm along the 5 mm axis)."
    );
    println!(
        "array centre MNI mm: ({:.1}, {:.1}, {:.1}), normal inferior, long axis A–P, footprint {:.0}×{:.0} mm",
        ARRAY_CENTER_MM[0], ARRAY_CENTER_MM[1], ARRAY_CENTER_MM[2], APERTURE_LR_MM, APERTURE_AP_MM
    );
    skipped_targets();

    let lr = axis_layout(APERTURE_LR_MM * 1.0e-3);
    let ap = axis_layout(APERTURE_AP_MM * 1.0e-3);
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

    let spec = propagation_spec()?;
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
        println!("  steer from inferior: {steer:.1}° (pitch is grating-lobe-free to {STEER_LIMIT_DEG:.0}°)");
        if steer > STEER_LIMIT_DEG {
            println!(
                "  this target is past the {STEER_LIMIT_DEG:.0}° pitch limit, so a grating lobe is expected"
            );
        }
        let started = Instant::now();
        let volume = propagate(focus, &lr, &ap, &spec)?;
        let path = out_dir.join(format!("pressure_{}.nii.gz", focus.key));
        write_template_nifti(&path, &volume)?;
        check_header(&path)?;
        let focus_pa = sample_mm(&volume, focus.mni_mm);
        let ap_off = sample_mm(&volume, add_mm(focus.mni_mm, [0.0, 10.0, 0.0]));
        let lr_off = sample_mm(&volume, add_mm(focus.mni_mm, [10.0, 0.0, 0.0]));
        println!(
            "  wrote {} in {:.1}s; |p| at focus {:.1} Pa, 10 mm anterior {:.1} Pa, 10 mm right {:.1} Pa",
            path.display(),
            started.elapsed().as_secs_f64(),
            focus_pa,
            ap_off,
            lr_off
        );
    }
    Ok(())
}

fn parse_args() -> (PathBuf, Option<String>) {
    let mut out = PathBuf::from("target/sss_mni_rayleigh");
    let mut only = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().unwrap_or_default()),
            "--only" => only = args.next(),
            _ => {}
        }
    }
    (out, only)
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

/// Pitch that keeps the first grating lobe out of real space up to [`STEER_LIMIT_DEG`].
///
/// `sin θ = sin θ_s − λ/p ≤ −1` gives `p ≤ λ / (1 + sin θ_s)`. Same rule as
/// `linear_array_neuromodulation`.
fn pitch_m() -> f64 {
    let limit = STEER_LIMIT_DEG.to_radians();
    (SOUND_SPEED_M_S / FREQUENCY_HZ) / (1.0 + limit.sin())
}

/// One axis of the matrix. Pitch is at most the grating-lobe limit, and the
/// outer edges of the end elements sit on the requested footprint.
struct AxisLayout {
    centres_m: Vec<f64>,
    pitch_m: f64,
    element_m: f64,
}

fn axis_layout(span_m: f64) -> AxisLayout {
    let limit = pitch_m();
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

fn propagation_spec() -> Result<RayleighIntegralSpec> {
    let wavenumber = std::f64::consts::TAU * FREQUENCY_HZ / SOUND_SPEED_M_S;
    let db_per_m = ALPHA_DB_CM_MHZ * 100.0 * (FREQUENCY_HZ / 1.0e6);
    let attenuation_np_m = db_per_m / NP_TO_DB;
    RayleighIntegralSpec::new(
        wavenumber,
        attenuation_np_m,
        QUADRATURE_ORDER,
        QUADRATURE_ORDER,
    )
    .map_err(|error| anyhow!("{error:?}"))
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
