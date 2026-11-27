#!/usr/bin/env python3

"""
Author: Ryan Muetzel
Email:
Created 16 Feb 2025
License:
Version 0.10.0

Usage:
    # build a printable mesh from FreeSurfer output
    python3 build_3dprint_mesh.py -sd $SUBJECTS_DIR -s sub-01 -md /path/to/meshes

    # check an existing STL (and optionally write a repaired copy)
    python3 build_3dprint_mesh.py --check bh.wholebrain.smoothed.stl
    python3 build_3dprint_mesh.py --check bh.wholebrain.smoothed.stl --repair-to fixed.stl

Description:
    Code to convert freesurfer surface meshes to 3D printable meshes.
    Relies heavily on:
    https://github.com/miykael/3dprintyourbrain
    Relies heavily on:
    bambulabs printing setup.

    Output units are mm, so 100% scale in the slicer = life size.

Changes in 0.10.0:
    - Final mesh is repaired (internal/stray shells dropped, holes filled) and then
      validated: the script refuses to write a mesh that has holes, non-manifold
      edges, flipped faces, or more than one shell. A hole in the outer surface is
      what made the slicer silently skip layers and split the print in two.
    - Stray-shell removal is relative to the largest shell instead of a fixed
      10000-face cutoff (the internal shells in sub-cg were ~18-19k faces and
      slipped through).
    - Every external command is checked; a failing FreeSurfer step now stops the
      run instead of silently producing a stale or empty mesh.
    - fslmaths dependency removed (binarisation done with nibabel/numpy).
    - Fixed check_env (crashed with TypeError / NameError when FREESURFER_HOME
      was unset or wrong).
    - --check mode to validate/repair any existing STL.
    - Progress bar with per-step and total elapsed time (--no-progress to disable).
"""

import argparse
import logging
import os
import shutil
import subprocess as sp
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# nibabel / pymeshlab / scipy are imported where needed so --check only needs
# pymeshlab + scipy, and the repair functions can be imported on their own.

overWrite = False

# aseg labels REMOVED from the subcortical volume (the cortex comes from the pial
# surfaces instead). What remains is cerebellum, brainstem, ventral DC and CC.
ASEG_EXCLUDE = [2, 3, 24, 31, 41, 42, 63, 72, 77, 51, 52, 13, 12, 43, 50, 4, 11,
                26, 58, 49, 10, 17, 18, 53, 54, 44, 5, 80, 14, 15, 30, 62]
# labels that get mri_pretess (topology clean-up before tessellation)
PRETESS_LABELS = [7, 8, 16, 28, 46, 47, 60, 251, 252, 253, 254, 255]

REQUIRED_PROGRAMS = ["mris_convert", "mri_pretess", "mri_tessellate"]


# ---------------------------------------------------------------------------
# environment / helpers
# ---------------------------------------------------------------------------
def check_env(varname: str) -> Path:
    """Return an environment variable as a Path, or raise if unset / not a dir."""
    value = os.environ.get(varname)
    if not value:
        raise EnvironmentError(f"Environment variable {varname} is not set.")
    path = Path(value)
    if not path.is_dir():
        raise NotADirectoryError(f"{varname}={value} is not an existing directory.")
    return path


def check_programs_exist(programs):
    """Make sure every external program we call is on PATH (fail early, all at once)."""
    missing = [p for p in programs if shutil.which(p) is None]
    if missing:
        raise EnvironmentError(f"Not found in PATH: {', '.join(missing)}")


def run(cmd):
    """Run an external command, log it, and raise if it fails."""
    cmd = [str(c) for c in cmd]
    logging.info(f"Running: {' '.join(cmd)}")
    result = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE, text=True)
    if result.returncode != 0:
        logging.error(result.stdout)
        logging.error(result.stderr)
        raise RuntimeError(f"{cmd[0]} failed with exit code {result.returncode}")
    logging.debug(result.stdout)
    return result


def needs_update(path: Path) -> bool:
    if path.exists() and not overWrite:
        logging.info(f"exists, skipping (use --clobber to overwrite): {path}")
        return False
    return True


# ---------------------------------------------------------------------------
# progress bar
# ---------------------------------------------------------------------------
def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Progress:
    """
    Step-based progress bar pinned to the bottom line of the terminal:

        [██████████░░░░░░░░░░░░░░]  5/11  mri_tessellate  00:42 | total 03:10

    Log messages print above it. The step clock ticks once a second while a
    step runs. When output is not a terminal (redirected to a file, cluster
    job), or with --no-progress, it just logs "[5/11] step name" lines instead.
    """

    def __init__(self, total: int = 0, enabled: bool = True, stream=sys.stderr):
        self.total = total
        self.done = 0
        self.label = ""
        self.detail = ""
        self.stream = stream
        self.live = enabled and total > 0 and stream.isatty()
        enc = (getattr(stream, "encoding", "") or "").lower()
        self.fill, self.empty = ("█", "░") if enc.startswith("utf") else ("#", "-")
        self.t0 = self.step_t0 = time.monotonic()
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        if self.live:
            self._thread = threading.Thread(target=self._tick, daemon=True)
            self._thread.start()

    # -- drawing ----------------------------------------------------------
    def _line(self) -> str:
        width = 24
        filled = int(width * self.done / self.total)
        now = time.monotonic()
        label = f"{self.label} - {self.detail}" if self.detail else self.label
        line = (f"[{self.fill * filled}{self.empty * (width - filled)}] "
                f"{self.done:>{len(str(self.total))}}/{self.total}  {label}  "
                f"{_fmt_time(now - self.step_t0)} | total {_fmt_time(now - self.t0)}")
        cols = shutil.get_terminal_size((100, 20)).columns
        return line[: cols - 1]   # never wrap, or \r can't redraw the line

    def draw(self):
        if self.live and (self.label or self.done):
            with self.lock:
                self.stream.write("\r" + self._line() + "\x1b[K")
                self.stream.flush()

    def clear(self):
        if self.live:
            with self.lock:
                self.stream.write("\r\x1b[K")
                self.stream.flush()

    def _tick(self):
        while not self._stop.wait(1.0):
            self.draw()

    # -- API --------------------------------------------------------------
    @contextmanager
    def step(self, label: str):
        """Wrap one pipeline step; the bar advances when the block finishes."""
        self.label, self.detail = label, ""
        self.step_t0 = time.monotonic()
        if self.live:
            self.draw()
        elif self.total:
            logging.info(f"[{self.done + 1}/{self.total}] {label}")
        try:
            yield self
        finally:
            took = time.monotonic() - self.step_t0
            self.done += 1
            if took >= 1:
                logging.debug(f"{label} took {_fmt_time(took)}")
            self.draw()

    def set_detail(self, text: str):
        """Extra info for the current step, e.g. 'label 16 (3/12)'."""
        self.detail = text
        if self.live:
            self.draw()
        else:
            logging.info(f"    {self.label}: {text}")

    def skip(self, n: int, why: str = "already done"):
        """Advance over steps that don't need to run."""
        self.done += n
        if not self.live and self.total:
            logging.info(f"[{self.done}/{self.total}] skipped {n} step(s): {why}")
        self.draw()

    def close(self, ok: bool = True):
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.clear()
        self.live = False
        if self.total and ok:
            logging.info(f"finished {self.done}/{self.total} steps in {_fmt_time(time.monotonic() - self.t0)}")


class ProgressLogHandler(logging.StreamHandler):
    """Clears the progress bar before each log line and redraws it after."""

    def emit(self, record):
        with progress.lock:
            progress.clear()
            super().emit(record)
            progress.draw()


progress = Progress(enabled=False)   # replaced in main()


# ---------------------------------------------------------------------------
# mesh checking / repair (numpy + scipy only, independent of pymeshlab)
# ---------------------------------------------------------------------------
def _components(F: np.ndarray, n_verts: int):
    """Label faces by connected shell. Returns (face_labels, faces_per_label)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    r = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    c = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    g = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n_verts, n_verts))
    _, vlab = connected_components(g, directed=False)
    flab = vlab[F[:, 0]]
    _, flab = np.unique(flab, return_inverse=True)
    return flab, np.bincount(flab)


def _directed_edges(F: np.ndarray) -> np.ndarray:
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])


def mesh_report(V: np.ndarray, F: np.ndarray) -> dict:
    """Printability stats for a triangle mesh."""
    E = _directed_edges(F)
    und, und_cnt = np.unique(np.sort(E, axis=1), axis=0, return_counts=True)
    _, dir_cnt = np.unique(E, axis=0, return_counts=True)
    _, comp_sizes = _components(F, len(V))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    return {
        "vertices": len(V),
        "faces": len(F),
        "shells": len(comp_sizes),
        "shell_face_counts": sorted(comp_sizes.tolist(), reverse=True),
        "open_edges": int((und_cnt == 1).sum()),          # holes
        "nonmanifold_edges": int((und_cnt > 2).sum()),     # >2 faces on an edge
        "flipped_edges": int((dir_cnt > 1).sum()),         # inconsistent winding
        "volume_mm3": float(volume),
        "size_mm": (V.max(0) - V.min(0)).round(1).tolist(),
    }


def log_report(rep: dict, label: str):
    logging.info(
        f"[{label}] {rep['faces']} faces, {rep['shells']} shell(s) "
        f"{rep['shell_face_counts'][:5]}, open edges {rep['open_edges']}, "
        f"non-manifold edges {rep['nonmanifold_edges']}, flipped edges {rep['flipped_edges']}, "
        f"size {rep['size_mm']} mm, volume {rep['volume_mm3'] / 1000:.1f} cm3"
    )


def repair_for_print(V: np.ndarray, F: np.ndarray, keep_frac: float = 0.2,
                     max_hole_edges: int = 500):
    """
    Make a mesh printable as a single solid:
      1. drop shells smaller than keep_frac * largest shell (stray bits and
         internal cavity shells), logging what was dropped;
      2. fill every remaining hole (boundary loop) with a fan of triangles
         around the loop centroid, wound to match the surrounding surface.
    Holes longer than max_hole_edges are not filled; that usually means a
    real upstream problem, so we raise instead of papering over it.
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)

    # 1. shells
    flab, sizes = _components(F, len(V))
    keep = np.flatnonzero(sizes >= keep_frac * sizes.max())
    dropped = sorted(np.delete(sizes, keep).tolist(), reverse=True)
    if dropped:
        logging.warning(f"dropping {len(dropped)} small/internal shell(s) with face counts {dropped[:10]}")
    if len(keep) > 1:
        logging.warning(f"{len(keep)} large shells remain {sorted(sizes[keep].tolist(), reverse=True)} "
                        f"- the print would come out in separate pieces")
    F = F[np.isin(flab, keep)]
    used = np.unique(F)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]

    # 2. holes
    E = _directed_edges(F)
    _, inv, und_cnt = np.unique(np.sort(E, axis=1), axis=0,
                                return_inverse=True, return_counts=True)
    if (und_cnt > 2).any():
        raise RuntimeError("mesh has non-manifold edges; run meshing_repair_non_manifold_edges first")
    boundary = E[und_cnt[inv.ravel()] == 1].tolist()   # edges with a face on one side only
    nxt = {}
    for a, b in boundary:
        if a in nxt:
            raise RuntimeError(f"boundary vertex {a} is pinched (two holes touch); "
                               "run meshing_repair_non_manifold_vertices first")
        nxt[a] = b
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        loops.append(loop)

    new_V, new_F = [V], [F]
    n = len(V)
    for loop in loops:
        if len(loop) > max_hole_edges:
            raise RuntimeError(f"hole with {len(loop)} edges is too large to fill safely "
                               f"(max_hole_edges={max_hole_edges}); check the upstream meshes")
        centroid = V[loop].mean(axis=0)
        new_V.append(centroid[None])
        ring = np.array(loop)
        # surrounding faces use edge a->b, so the patch uses b->a
        new_F.append(np.column_stack([np.roll(ring, -1), ring, np.full(len(ring), n)]))
        n += 1
    if loops:
        logging.warning(f"filled {len(loops)} hole(s) with {sorted(map(len, loops), reverse=True)} edges")
    return np.vstack(new_V), np.vstack(new_F)


def assert_printable(V: np.ndarray, F: np.ndarray, label: str = "final",
                     allow_multiple_shells: bool = False) -> dict:
    """Raise if the mesh would not slice as one closed solid."""
    rep = mesh_report(V, F)
    log_report(rep, label)
    problems = []
    if rep["open_edges"]:
        problems.append(f"{rep['open_edges']} open edges (holes) - slicer will drop layers there")
    if rep["nonmanifold_edges"]:
        problems.append(f"{rep['nonmanifold_edges']} non-manifold edges")
    if rep["flipped_edges"]:
        problems.append(f"{rep['flipped_edges']} edges with inconsistent face winding")
    if rep["volume_mm3"] <= 0:
        problems.append("negative volume (normals point inwards)")
    if rep["shells"] > 1 and not allow_multiple_shells:
        problems.append(f"{rep['shells']} separate shells {rep['shell_face_counts'][:5]}")
    if problems:
        raise RuntimeError(f"[{label}] mesh is not printable: " + "; ".join(problems))
    logging.info(f"[{label}] mesh is watertight, one shell - OK to print")
    return rep


# pymeshlab <-> numpy glue
def pml_percentage(value: float):
    """
    Percentage-of-bounding-box-diagonal parameter, for any pymeshlab version.
    PyMeshLab 2023.12 renamed Percentage -> PercentageValue (and
    AbsoluteValue -> PureValue); older versions only have Percentage.
    """
    import pymeshlab as pml
    cls = getattr(pml, "PercentageValue", None) or getattr(pml, "Percentage")
    return cls(value)


def ms_to_arrays(ms):
    m = ms.current_mesh()
    return m.vertex_matrix().copy(), m.face_matrix().copy()


def arrays_to_ms(ms, V, F, name="mesh"):
    import pymeshlab as pml
    ms.clear()
    ms.add_mesh(pml.Mesh(vertex_matrix=V, face_matrix=F.astype(np.int32)), name)


# ---------------------------------------------------------------------------
# FreeSurfer -> STL
# ---------------------------------------------------------------------------
def cvt_fsSurf_to_stl(lh_pial: Path, rh_pial: Path, oDir: Path) -> Path:
    """Combine lh/rh pial surfaces into one STL with mris_convert."""
    for p in (lh_pial, rh_pial):
        if not p.exists():
            raise FileNotFoundError(f"Missing surface: {p}")
    oDir.mkdir(parents=True, exist_ok=True)
    oFile = oDir / "bh.cortical.stl"
    with progress.step("Converting pial surfaces"):
        if needs_update(oFile):
            run(["mris_convert", "--combinesurfs", lh_pial, rh_pial, oFile])
    return oFile


def cvt_aseg_to_stl(subj: str, subjects_dir: Path, oDir: Path) -> Path:
    """Build a subcortical (cerebellum, brainstem, ventral DC, CC) STL from aseg."""
    import nibabel as nb
    aseg = subjects_dir / subj / "mri" / "aseg.mgz"
    norm = subjects_dir / subj / "mri" / "norm.mgz"
    for p in (aseg, norm):
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")

    # 1. remove the labels covered by the pial surfaces; keep the label values
    #    because mri_pretess works per label. Written uncompressed for mri_pretess.
    #    Work on a temp file and rename at the end, so a failed run never leaves a
    #    half-processed file that the next run would skip.
    pretessVol = oDir / "subcortical_pretess.nii"
    tmpVol = oDir / "subcortical_pretess_tmp.nii"
    with progress.step("Masking aseg"):
        do_pretess = needs_update(pretessVol)
        if do_pretess:
            img = nb.load(str(aseg))
            data = np.asarray(img.dataobj)
            data = np.where(np.isin(data, ASEG_EXCLUDE), 0, data).astype(np.float32)
            nb.save(nb.Nifti1Image(data, img.affine, img.header), str(tmpVol))
    with progress.step("mri_pretess"):
        if do_pretess:
            for i, label in enumerate(PRETESS_LABELS, 1):
                progress.set_detail(f"label {label} ({i}/{len(PRETESS_LABELS)})")
                run(["mri_pretess", tmpVol, label, norm, tmpVol])
            tmpVol.replace(pretessVol)

    # 2. binarise (replaces fslmaths -bin)
    tessInput = oDir / "subcortical_bin.nii.gz"
    with progress.step("Binarising"):
        if needs_update(tessInput):
            img = nb.load(str(pretessVol))
            binary = (np.asarray(img.dataobj) > 0).astype(np.uint8)
            nb.save(nb.Nifti1Image(binary, img.affine), str(tessInput))

    # 3. tessellate and convert
    tessOut = oDir / "subcortical"
    with progress.step("mri_tessellate"):
        if needs_update(tessOut):
            run(["mri_tessellate", tessInput, 1, tessOut])
    subcortStl = oDir / "subcortical.stl"
    with progress.step("Converting subcortical surface"):
        if needs_update(subcortStl):
            run(["mris_convert", tessOut, subcortStl])
    return subcortStl


FS_STEPS = 6          # steps in cvt_fsSurf_to_stl + cvt_aseg_to_stl
MESH_STEPS = 5        # steps in create_printable_mesh (+2 with useSepSmoothed)


def create_printable_mesh(cortexMesh: Path, subcortMesh: Path, oDir: Path,
                          useSepSmoothed: bool = False, stepsmoothnumCort: int = 100,
                          stepsmoothnumsubCort: int = 8, resamplePrecision: float = 0.275,
                          resampleOffsetPerc: float = 52.5, keepShellFrac: float = 0.2,
                          maxHoleEdges: int = 500, lapSmoothSteps: int = 3) -> Path:
    """Merge cortex + subcortical meshes, resample to one surface, repair, validate, save."""
    import pymeshlab as pml

    smoothedCortex = oDir / "bh.cortex.smoothed.stl"
    smoothedSubcort = oDir / "bh.subcort.smoothed.stl"
    # only needed when useSepSmoothed is set (previously always computed, then unused)
    if useSepSmoothed:
        progress.total += 2
        for src, dst, steps, what in ((cortexMesh, smoothedCortex, stepsmoothnumCort, "cortex"),
                                      (subcortMesh, smoothedSubcort, stepsmoothnumsubCort, "subcortical")):
            with progress.step(f"Smoothing {what}"):
                if needs_update(dst):
                    ms = pml.MeshSet()
                    ms.load_new_mesh(str(src))
                    ms.apply_coord_laplacian_smoothing_scale_dependent(stepsmoothnum=steps)
                    ms.save_current_mesh(str(dst), binary=True)
                    logging.info(f"created: {dst}")

    wholeBrainMesh = oDir.parent / "bh.wholebrain.smoothed.stl"
    if not needs_update(wholeBrainMesh):
        progress.skip(MESH_STEPS, f"{wholeBrainMesh.name} exists")
        return wholeBrainMesh

    with progress.step("Merging meshes"):
        ms = pml.MeshSet()
        ms.load_new_mesh(str(smoothedCortex if useSepSmoothed else cortexMesh))
        ms.load_new_mesh(str(smoothedSubcort if useSepSmoothed else subcortMesh))
        ms.generate_by_merging_visible_meshes()
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()

    with progress.step("Resampling (slowest step)"):
        ms.generate_resampled_uniform_mesh(cellsize=pml_percentage(resamplePrecision),
                                           offset=pml_percentage(resampleOffsetPerc))
        # the resampled surface can contain slivers that break the hole tracing
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()

    with progress.step("Repairing (stray shells, holes)"):
        V, F = ms_to_arrays(ms)
        log_report(mesh_report(V, F), "after resampling")
        V, F = repair_for_print(V, F, keep_frac=keepShellFrac, max_hole_edges=maxHoleEdges)
        assert_printable(V, F, "after repair")   # fail before smoothing if repair didn't work
        arrays_to_ms(ms, V, F, "wholebrain")

    with progress.step("Final smoothing"):
        ms.apply_coord_laplacian_smoothing(stepsmoothnum=lapSmoothSteps)

    with progress.step("Checking and saving"):
        # smoothing doesn't change topology, but check what we actually write
        assert_printable(*ms_to_arrays(ms), "final")
        ms.save_current_mesh(str(wholeBrainMesh), binary=True)
        logging.info(f"saved: {wholeBrainMesh}")
    return wholeBrainMesh


def check_existing(stl: Path, repair_to: Path = None):
    """Validate an existing mesh; optionally write a repaired copy."""
    import pymeshlab as pml
    with progress.step(f"Loading {stl.name}"):
        ms = pml.MeshSet()
        ms.load_new_mesh(str(stl))
        V, F = ms_to_arrays(ms)
    if repair_to is None:
        with progress.step("Checking"):
            try:
                assert_printable(V, F, stl.name)
            except RuntimeError as e:
                logging.error(e)
                return 1
        return 0
    with progress.step("Checking"):
        log_report(mesh_report(V, F), stl.name)
    with progress.step("Repairing"):
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        V, F = repair_for_print(*ms_to_arrays(ms))
        assert_printable(V, F, "repaired")
    with progress.step("Saving"):
        arrays_to_ms(ms, V, F)
        ms.save_current_mesh(str(repair_to), binary=True)
        logging.info(f"saved: {repair_to}")
    return 0


# ---------------------------------------------------------------------------
def main(argv=None):
    global overWrite, progress

    parser = argparse.ArgumentParser(
        description="Create 3D surface meshes of freesurfer output suitable for 3D printing")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("-c", "--clobber", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("-sd", "--subjectsDir", type=Path, help="FreeSurfer SUBJECTS_DIR")
    parser.add_argument("-s", "--subjid", help="Participant ID (as stored in SUBJECTS_DIR)")
    parser.add_argument("-md", "--meshDir", type=Path, help="Output folder to store mesh files")
    parser.add_argument("--check", type=Path, metavar="STL",
                        help="Only check an existing mesh for printability")
    parser.add_argument("--repair-to", type=Path, metavar="STL",
                        help="With --check: write a repaired copy here")
    parser.add_argument("--no-progress", action="store_true",
                        help="Plain log lines instead of a progress bar")
    args = parser.parse_args(argv)

    if args.check:
        total = 2 if args.repair_to is None else 4
    else:
        if not (args.subjectsDir and args.subjid and args.meshDir):
            parser.error("-sd, -s and -md are required (unless using --check)")
        total = FS_STEPS + MESH_STEPS

    progress = Progress(total, enabled=not args.no_progress)
    handler = ProgressLogHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        handlers=[handler], force=True)
    overWrite = args.clobber

    ok = False
    try:
        if args.check:
            rc = check_existing(args.check, args.repair_to)
            ok = rc == 0
            return rc

        check_env("FREESURFER_HOME")
        check_programs_exist(REQUIRED_PROGRAMS)

        subjects_dir, subjid, meshDir = args.subjectsDir, args.subjid, args.meshDir
        logging.info(f"SUBJECTS_DIR: {subjects_dir}")
        logging.info(f"Subject ID:   {subjid}")
        logging.info(f"Mesh Output:  {meshDir}")

        oDir = meshDir / subjid / "preprocessing"
        cortexMesh = cvt_fsSurf_to_stl(subjects_dir / subjid / "surf" / "lh.pial",
                                       subjects_dir / subjid / "surf" / "rh.pial", oDir)
        subcortMesh = cvt_aseg_to_stl(subjid, subjects_dir, oDir)
        create_printable_mesh(cortexMesh, subcortMesh, oDir)
        ok = True
        return 0
    finally:
        progress.close(ok)   # clears the bar so errors/tracebacks print cleanly


if __name__ == "__main__":
    sys.exit(main())
