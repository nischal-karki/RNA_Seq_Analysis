#!/usr/bin/env python3
"""
Multi-BAM statistics summary plot using pysam + matplotlib with multi-core parallelism.

Features:
  - Single unified summary figure when multiple BAMs are provided (overlaid panels)
  - Optional GFF3 annotation: compares coverage in annotated vs unannotated regions
  - Per-chromosome parallelism for read-stats and coverage computation
  - GC bias computation requires a reference FASTA

Usage examples:
  # Single BAM
  python bam_stats.py sample.bam -o stats.png

  # Multi-BAM summary overlay
  python bam_stats.py a.bam b.bam c.bam -o summary.png

  # With GFF3 annotation (uses 'exon' features, 16 threads)
  python bam_stats.py *.bam --gff3 annot.gff3 --gff3-feature exon -t 16 -o out.png

  # Full run with reference and annotations
  python bam_stats.py *.bam -f ref.fa --gff3 annot.gff3 --gff3-feature gene \
      --max-windows 50000 -o out.png
"""

import bisect
import multiprocessing as mp
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import pysam

# ─── Optional progress bar ───────────────────────────────────────────────────
try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False
    def tqdm(iterable=None, **kwargs):           # noqa: E302
        return iterable
    print("tqdm not found – progress bars disabled. Install with: pip install tqdm",
          file=sys.stderr)

# ─── Constants ────────────────────────────────────────────────────────────────
A, C, G, T, N = 0, 1, 2, 3, 4
BASE_MAP = {
    ord('A'): A, ord('a'): A,
    ord('C'): C, ord('c'): C,
    ord('G'): G, ord('g'): G,
    ord('T'): T, ord('t'): T,
}

# Colour palette for overlaid BAMs (cycles automatically)
PALETTE = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
]

def _col(i):
    return PALETTE[i % len(PALETTE)]


# ─── GFF3 parser & interval helpers ──────────────────────────────────────────

def parse_gff3(gff3_path, feature_type, attribute_id="ID"):
    """
    Parse a GFF3 file and return merged, sorted intervals per chromosome.

    Parameters
    ----------
    gff3_path    : str  – path to GFF3 file
    feature_type : str  – feature column value to keep (e.g. "gene", "exon", "CDS")
    attribute_id : str  – attribute key used to name features (informational only)

    Returns
    -------
    dict  {chrom: (sorted_starts_list, sorted_ends_list)}
          coordinates are 0-based half-open [start, end)
    """
    raw = defaultdict(list)
    n_raw = 0
    with open(gff3_path) as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 9:
                continue
            chrom, _, feat, start, end = (
                parts[0], parts[1], parts[2], parts[3], parts[4]
            )
            if feat != feature_type:
                continue
            # GFF3 is 1-based, fully-closed → convert to 0-based half-open
            s, e = int(start) - 1, int(end)
            raw[chrom].append((s, e))
            n_raw += 1

    if n_raw == 0:
        print(f"  WARNING: no '{feature_type}' features found in {gff3_path}.",
              file=sys.stderr)

    # Merge overlapping / adjacent intervals per chromosome
    merged = {}
    for chrom, ivs in raw.items():
        ivs.sort()
        result = []
        cs, ce = ivs[0]
        for s, e in ivs[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                result.append((cs, ce))
                cs, ce = s, e
        result.append((cs, ce))
        merged[chrom] = (
            [iv[0] for iv in result],   # sorted_starts
            [iv[1] for iv in result],   # sorted_ends
        )

    total = sum(len(v[0]) for v in merged.values())
    print(
        f"  Loaded {n_raw} raw → {total} merged '{feature_type}' intervals "
        f"across {len(merged)} chromosomes.",
        file=sys.stderr,
    )
    return merged


def _is_annotated(win_start, win_end, sorted_starts, sorted_ends):
    """
    Return True if the half-open window [win_start, win_end) overlaps any
    merged (non-overlapping, sorted) annotation interval.

    Uses a single bisect call – O(log n) per window.
    """
    if not sorted_starts:
        return False
    # Rightmost interval whose start is < win_end
    idx = bisect.bisect_left(sorted_starts, win_end) - 1
    return idx >= 0 and sorted_ends[idx] > win_start


# ─── Worker: per-chromosome read statistics ───────────────────────────────────

def _read_stats_worker(args):
    """
    Process one chromosome. Returns arrays for ACGT counts, per-cycle quality
    sums/counts (R1 and R2), insert sizes, and per-read GC fractions.
    """
    bam_path, chrom, max_len_hint = args
    bam = pysam.AlignmentFile(bam_path, "rb")

    acgt_counts = qual_sum_r1 = qual_cnt_r1 = qual_sum_r2 = qual_cnt_r2 = None
    insert_sizes, read_gcs = [], []

    def _ensure(new_len):
        nonlocal acgt_counts, qual_sum_r1, qual_cnt_r1, qual_sum_r2, qual_cnt_r2
        if acgt_counts is None or new_len > acgt_counts.shape[1]:
            cap = max(new_len, max_len_hint)
            if acgt_counts is None:
                acgt_counts  = np.zeros((5, cap), dtype=np.int64)
                qual_sum_r1  = np.zeros(cap, dtype=np.float64)
                qual_cnt_r1  = np.zeros(cap, dtype=np.int64)
                qual_sum_r2  = np.zeros(cap, dtype=np.float64)
                qual_cnt_r2  = np.zeros(cap, dtype=np.int64)
            else:
                pad = cap - acgt_counts.shape[1]
                acgt_counts = np.pad(acgt_counts, ((0, 0), (0, pad)))
                qual_sum_r1 = np.pad(qual_sum_r1, (0, pad))
                qual_cnt_r1 = np.pad(qual_cnt_r1, (0, pad))
                qual_sum_r2 = np.pad(qual_sum_r2, (0, pad))
                qual_cnt_r2 = np.pad(qual_cnt_r2, (0, pad))

    try:
        for read in bam.fetch(chrom, until_eof=False):
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            seq  = read.query_sequence
            qual = read.query_qualities
            if seq is None or qual is None:
                continue

            rlen = len(seq)
            _ensure(rlen)

            seq_bytes = seq.encode('ascii')
            is_r2 = read.is_read2
            for i in range(rlen):
                acgt_counts[BASE_MAP.get(seq_bytes[i], N), i] += 1
                q = qual[i]
                if is_r2:
                    qual_sum_r2[i] += q
                    qual_cnt_r2[i] += 1
                else:
                    qual_sum_r1[i] += q
                    qual_cnt_r1[i] += 1

            gc = seq.count('G') + seq.count('C') + seq.count('g') + seq.count('c')
            read_gcs.append(gc / rlen)

            if read.is_proper_pair and read.is_read1:
                isize = abs(read.template_length)
                if 0 < isize < 10_000:
                    insert_sizes.append(isize)

    except ValueError:
        pass
    finally:
        bam.close()

    if acgt_counts is not None:
        used = acgt_counts.shape[1]
        while used > 0 and np.all(acgt_counts[:, used - 1] == 0):
            used -= 1
        acgt_counts = acgt_counts[:, :used]
        qual_sum_r1 = qual_sum_r1[:used]
        qual_cnt_r1 = qual_cnt_r1[:used]
        qual_sum_r2 = qual_sum_r2[:used]
        qual_cnt_r2 = qual_cnt_r2[:used]
    else:
        z5 = np.zeros((5, 0), dtype=np.int64)
        zf = np.zeros(0, dtype=np.float64)
        zi = np.zeros(0, dtype=np.int64)
        acgt_counts = z5
        qual_sum_r1 = qual_sum_r2 = zf
        qual_cnt_r1 = qual_cnt_r2 = zi

    return (acgt_counts, qual_sum_r1, qual_cnt_r1,
            qual_sum_r2, qual_cnt_r2, insert_sizes, read_gcs)


# ─── Worker: GC bias ─────────────────────────────────────────────────────────

def _gc_bias_worker(args):
    bam_path, fasta_path, chrom_list, window_size, max_windows = args
    bam = pysam.AlignmentFile(bam_path, "rb")
    ref = pysam.FastaFile(fasta_path)
    gc_vals, cov_vals, done = [], [], 0

    for chrom in chrom_list:
        seq = ref.fetch(chrom).upper()
        for start in range(0, len(seq), window_size):
            end = start + window_size
            if end > len(seq):
                break
            win = seq[start:end]
            gc_vals.append((win.count('G') + win.count('C')) / window_size * 100)
            cov_tuple = bam.count_coverage(chrom, start, end, quality_threshold=0)
            cov_vals.append(float(np.mean(np.sum(cov_tuple, axis=0))))
            done += 1
            if max_windows and done >= max_windows:
                break
        if max_windows and done >= max_windows:
            break

    bam.close()
    ref.close()
    return gc_vals, cov_vals


# ─── Worker: annotated vs unannotated coverage ───────────────────────────────

def _ann_cov_worker(args):
    """
    Scan windows across a list of chromosomes, classify each window as annotated
    or unannotated, and record mean per-base coverage.
    """
    bam_path, chrom_list, intervals_dict, window_size, max_windows = args
    bam = pysam.AlignmentFile(bam_path, "rb")
    ann_covs, unann_covs, done = [], [], 0

    for chrom in chrom_list:
        try:
            chrom_len = bam.get_reference_length(chrom)
        except Exception:
            continue

        starts, ends = intervals_dict.get(chrom, ([], []))

        for win_start in range(0, chrom_len, window_size):
            win_end = win_start + window_size
            if win_end > chrom_len:
                break
            try:
                cov = bam.count_coverage(chrom, win_start, win_end, quality_threshold=0)
                mean_cov = float(np.mean(np.sum(cov, axis=0)))
            except Exception:
                continue

            if _is_annotated(win_start, win_end, starts, ends):
                ann_covs.append(mean_cov)
            else:
                unann_covs.append(mean_cov)

            done += 1
            if max_windows and done >= max_windows:
                break
        if max_windows and done >= max_windows:
            break

    bam.close()
    return ann_covs, unann_covs


# ─── Parallel coordinators ────────────────────────────────────────────────────

def _pool_run(worker, args_list, desc, num_threads, show_progress):
    total = len(args_list)
    pbar = (tqdm(total=total, desc=desc, unit="chunk")
            if show_progress and _TQDM else None)
    with mp.Pool(processes=num_threads) as pool:
        fut = pool.map_async(worker, args_list)
        while not fut.ready():
            if pbar:
                pbar.n = total - fut._number_left
                pbar.refresh()
            fut.wait(1)
        results = fut.get()
    if pbar:
        pbar.close()
    return results


def compute_read_stats(bam_path, num_threads, show_progress=True):
    """Aggregate per-cycle and per-read statistics across all chromosomes."""
    bam = pysam.AlignmentFile(bam_path, "rb")
    chroms = list(bam.references)
    bam.close()
    if not chroms:
        raise ValueError(f"No reference sequences in {bam_path}")

    results = _pool_run(
        _read_stats_worker,
        [(bam_path, c, 300) for c in chroms],
        desc=f"Read stats  {os.path.basename(bam_path)}",
        num_threads=num_threads,
        show_progress=show_progress,
    )

    gmax = max((r[0].shape[1] for r in results), default=0)
    tot_acgt = np.zeros((5, gmax), dtype=np.int64)
    tot_qs1  = np.zeros(gmax, dtype=np.float64)
    tot_qc1  = np.zeros(gmax, dtype=np.int64)
    tot_qs2  = np.zeros(gmax, dtype=np.float64)
    tot_qc2  = np.zeros(gmax, dtype=np.int64)
    isizes, gcs = [], []

    for acgt, qs1, qc1, qs2, qc2, ilist, gclist in results:
        l = acgt.shape[1]
        tot_acgt[:, :l] += acgt
        tot_qs1[:l] += qs1;  tot_qc1[:l] += qc1
        tot_qs2[:l] += qs2;  tot_qc2[:l] += qc2
        isizes.extend(ilist);  gcs.extend(gclist)

    # ACGT % per cycle (A=0 C=1 G=2 T=3)
    acgt_pct = np.zeros((4, gmax))
    col_totals = np.sum(tot_acgt[:4], axis=0)
    nonzero = col_totals > 0
    for b in range(4):
        acgt_pct[b, nonzero] = tot_acgt[b, nonzero] / col_totals[nonzero] * 100

    # GC% per cycle
    gc_per_cycle = acgt_pct[2] + acgt_pct[1]   # G + C

    def _safe_div(s, c):
        return np.divide(s, c,
                         out=np.full_like(s, np.nan),
                         where=c != 0)

    return {
        'cycles':       np.arange(1, gmax + 1),
        'acgt':         acgt_pct,
        'gc_per_cycle': gc_per_cycle,
        'mean_qual_r1': _safe_div(tot_qs1, tot_qc1),
        'mean_qual_r2': _safe_div(tot_qs2, tot_qc2),
        'insert_sizes': isizes,
        'read_gc':      gcs,
    }


def compute_gc_bias(bam_path, fasta_path, window_size, max_windows,
                    num_threads, show_progress):
    bam = pysam.AlignmentFile(bam_path, "rb")
    chroms = list(bam.references)
    bam.close()

    chunk_size = max(1, len(chroms) // num_threads)
    chunks = [chroms[i:i + chunk_size] for i in range(0, len(chroms), chunk_size)]
    max_per = (max_windows // num_threads) if max_windows else None

    results = _pool_run(
        _gc_bias_worker,
        [(bam_path, fasta_path, ch, window_size, max_per) for ch in chunks],
        desc=f"GC bias     {os.path.basename(bam_path)}",
        num_threads=num_threads,
        show_progress=show_progress,
    )

    gc, cov = [], []
    for g, c in results:
        gc.extend(g);  cov.extend(c)

    if max_windows and len(gc) > max_windows:
        gc, cov = gc[:max_windows], cov[:max_windows]

    gc  = np.array(gc)
    cov = np.array(cov)
    mean_c = np.mean(cov)
    return gc, (cov / mean_c if mean_c > 0 else cov)


def compute_annotated_coverage(bam_path, intervals_dict, window_size,
                                max_windows, num_threads, show_progress):
    """Return (ann_covs, unann_covs) numpy arrays."""
    bam = pysam.AlignmentFile(bam_path, "rb")
    chroms = list(bam.references)
    bam.close()

    chunk_size = max(1, len(chroms) // num_threads)
    chunks = [chroms[i:i + chunk_size] for i in range(0, len(chroms), chunk_size)]
    max_per = (max_windows // num_threads) if max_windows else None

    results = _pool_run(
        _ann_cov_worker,
        [(bam_path, ch, intervals_dict, window_size, max_per) for ch in chunks],
        desc=f"Ann. cov    {os.path.basename(bam_path)}",
        num_threads=num_threads,
        show_progress=show_progress,
    )

    ann, unann = [], []
    for a, u in results:
        ann.extend(a);  unann.extend(u)

    return np.array(ann, dtype=np.float64), np.array(unann, dtype=np.float64)


# ─── Summary plot ─────────────────────────────────────────────────────────────

def plot_summary(all_stats, bam_names, *,
                 gc_bias_all=None,
                 ann_cov_all=None,
                 feature_label="annotated",
                 output_file=None):
    """
    Build a single summary figure that overlays results from all BAM files.

    Layout (panels present only when data available):
      Row 1: [Qual R1]  [Qual R2 if PE]  [GC% / cycle]  [Insert size if PE]
      Row 2: [Read GC dist]  [GC bias if FASTA]  [Annotated vs Unann if GFF3]
    """
    has_r2      = any(np.any(~np.isnan(s['mean_qual_r2'])) for s in all_stats)
    has_insert  = any(len(s['insert_sizes']) > 0            for s in all_stats)
    has_gc_bias = gc_bias_all is not None
    has_ann     = ann_cov_all is not None

    # ── Mosaic layout ────────────────────────────────────────────────────────
    row1 = ["Qual_R1"]
    if has_r2:
        row1.append("Qual_R2")
    row1.append("GC_cycle")
    if has_insert:
        row1.append("Insert")

    row2 = ["GC_read"]
    if has_gc_bias:
        row2.append("GC_bias")
    if has_ann:
        row2.append("Ann_cov")

    # Pad rows to equal width with invisible spacers
    width = max(len(row1), len(row2))
    def _pad(row):
        while len(row) < width:
            row = row + [f"_sp{len(row)}"]
        return row
    row1, row2 = _pad(row1), _pad(row2)
    mosaic = [row1, row2]

    fig_w = max(6 * width, 12)
    fig, axes = plt.subplot_mosaic(mosaic, figsize=(fig_w, 10))
    fig.patch.set_facecolor('#F8F9FA')
    fig.suptitle("BAM Statistics Summary", fontsize=15, fontweight='bold', y=0.99)

    # ── Shared legend handles (one per BAM) ──────────────────────────────────
    legend_patches = [
        plt.Line2D([0], [0], color=_col(i), lw=2, label=name)
        for i, name in enumerate(bam_names)
    ]

    # ── Quality R1 ───────────────────────────────────────────────────────────
    ax = axes["Qual_R1"]
    for i, (s, name) in enumerate(zip(all_stats, bam_names)):
        q = s['mean_qual_r1']
        if np.any(~np.isnan(q)):
            ax.plot(s['cycles'], q, color=_col(i), lw=1.3, alpha=0.85)
    ax.set(xlabel="Cycle", ylabel="Mean Phred Quality",
           title="Quality per Cycle — Read 1")
    ax.grid(True, ls=':', alpha=0.5)

    # ── Quality R2 ───────────────────────────────────────────────────────────
    if has_r2:
        ax = axes["Qual_R2"]
        for i, (s, name) in enumerate(zip(all_stats, bam_names)):
            q = s['mean_qual_r2']
            if np.any(~np.isnan(q)):
                ax.plot(s['cycles'], q, color=_col(i), lw=1.3, alpha=0.85)
        ax.set(xlabel="Cycle", ylabel="Mean Phred Quality",
               title="Quality per Cycle — Read 2")
        ax.grid(True, ls=':', alpha=0.5)

    # ── GC% per cycle ────────────────────────────────────────────────────────
    ax = axes["GC_cycle"]
    for i, (s, name) in enumerate(zip(all_stats, bam_names)):
        ax.plot(s['cycles'], s['gc_per_cycle'],
                color=_col(i), lw=1.3, alpha=0.85)
    ax.set(xlabel="Cycle", ylabel="GC %",
           title="GC Content per Cycle")
    ax.grid(True, ls=':', alpha=0.5)

    # ── Insert size ──────────────────────────────────────────────────────────
    if has_insert:
        ax = axes["Insert"]
        for i, (s, name) in enumerate(zip(all_stats, bam_names)):
            isz = s['insert_sizes']
            if isz:
                p99 = np.percentile(isz, 99)
                ax.hist(isz, bins=120, range=(0, p99),
                        density=True, alpha=0.45, color=_col(i))
                ax.axvline(np.median(isz), color=_col(i), ls='--', lw=1, alpha=0.8)
        ax.set(xlabel="Insert Size (bp)", ylabel="Density",
               title="Insert Size Distribution\n(dashed = median)")

    # ── Read GC distribution ──────────────────────────────────────────────────
    ax = axes["GC_read"]
    for i, (s, name) in enumerate(zip(all_stats, bam_names)):
        if s['read_gc']:
            ax.hist(s['read_gc'], bins=60, range=(0, 1),
                    density=True, alpha=0.45, color=_col(i))
    ax.set(xlabel="GC Fraction", ylabel="Density",
           title="Read GC Content Distribution")

    # ── GC bias (line = binned mean per BAM) ─────────────────────────────────
    if has_gc_bias:
        ax = axes["GC_bias"]
        bins = np.linspace(0, 100, 51)
        centres = (bins[:-1] + bins[1:]) / 2
        for i, ((gc_v, norm_c), name) in enumerate(zip(gc_bias_all, bam_names)):
            means = []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mask = (gc_v >= b0) & (gc_v < b1)
                means.append(float(np.mean(norm_c[mask])) if mask.any() else np.nan)
            ax.plot(centres, means, color=_col(i), lw=1.5, alpha=0.85)
        ax.axhline(1.0, color='red', ls='--', lw=1, alpha=0.6, label='expected (1.0)')
        ax.set(xlabel="Reference window GC (%)", ylabel="Normalised Coverage",
               title="GC Bias (binned mean ± reference line)")
        ax.legend(fontsize='x-small')
        ax.grid(True, ls=':', alpha=0.4)

    # ── Annotated vs Unannotated coverage (violin) ────────────────────────────
    if has_ann:
        ax = axes["Ann_cov"]

        # Build violin data: for each BAM, two violins (ann / unann)
        vdata, vpos, vcols, vticks, vlabels = [], [], [], [], []
        gap = 3  # spacing between BAM groups

        for i, ((ann, unann), name) in enumerate(zip(ann_cov_all, bam_names)):
            base = i * gap
            short = name if len(name) <= 12 else name[:10] + "…"
            if ann.size > 0:
                vdata.append(ann);   vpos.append(base);     vcols.append(_col(i))
                vticks.append(base); vlabels.append(f"{short}\n{feature_label}")
            if unann.size > 0:
                vdata.append(unann); vpos.append(base + 1); vcols.append(_col(i))
                vticks.append(base + 1); vlabels.append(f"{short}\nunannotated")

        if vdata:
            parts = ax.violinplot(vdata, positions=vpos,
                                  showmedians=True, showextrema=False,
                                  widths=0.7)
            for body, col in zip(parts['bodies'], vcols):
                body.set_facecolor(col)
                body.set_edgecolor('white')
                body.set_alpha(0.65)
            parts['cmedians'].set(color='black', linewidth=1.5)

            # White dot at mean
            for d, p in zip(vdata, vpos):
                ax.scatter([p], [np.mean(d)], s=25, zorder=5,
                           color='white', edgecolors='black', linewidths=1)

            ax.set_xticks(vticks)
            ax.set_xticklabels(vlabels, fontsize=7)
            ax.set(ylabel="Mean Coverage",
                   title=f"Coverage: '{feature_label}' vs Unannotated Regions")
            ax.grid(True, axis='y', ls=':', alpha=0.5)

            # Summary stats table below plot
            rows_txt = []
            for i, ((ann, unann), name) in enumerate(zip(ann_cov_all, bam_names)):
                if ann.size > 0 and unann.size > 0:
                    ratio = np.mean(ann) / np.mean(unann) if np.mean(unann) > 0 else float('nan')
                    rows_txt.append(
                        f"{name}: ann μ={np.mean(ann):.2f}×  "
                        f"unann μ={np.mean(unann):.2f}×  ratio={ratio:.2f}"
                    )
            if rows_txt:
                ax.text(0.01, -0.18, "\n".join(rows_txt),
                        transform=ax.transAxes, fontsize=6.5,
                        va='top', family='monospace',
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))

    # ── Hide spacer panels ────────────────────────────────────────────────────
    for key, ax in axes.items():
        if key.startswith("_sp"):
            ax.set_visible(False)

    # ── Shared legend (top-right of figure) ──────────────────────────────────
    fig.legend(handles=legend_patches,
               loc='upper right', bbox_to_anchor=(0.99, 0.99),
               fontsize='small', framealpha=0.85, title="BAM files")

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight',
                    metadata={"Identifier": output_file})
        print(f"Plot saved → {output_file}", file=sys.stderr)
    else:
        plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────

def _resolve_output(out_arg, bam_names):
    """Return the final output file path (or None to display interactively)."""
    if out_arg is None:
        return None
    if os.path.isdir(out_arg):
        prefix = "_".join(bam_names[:3]) + ("_etc" if len(bam_names) > 3 else "")
        return os.path.join(out_arg, f"{prefix}_summary.png")
    # Ensure parent directory exists
    parent = os.path.dirname(out_arg)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return out_arg


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Multi-BAM statistics summary plot (pysam + matplotlib)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("bam_files", nargs='+',
                        help="Input BAM file(s) — all are overlaid in one summary figure")

    grp_ref = parser.add_argument_group("Reference / GC bias")
    grp_ref.add_argument("-f", "--fasta", metavar="FASTA",
                         help="Reference FASTA for GC bias computation")
    grp_ref.add_argument("-w", "--window-size", type=int, default=100, metavar="BP",
                         help="Window size (bp) for GC bias and annotation coverage")
    grp_ref.add_argument("--max-windows", type=int, default=None, metavar="N",
                         help="Max windows sampled per BAM (GC bias & annotation)")

    grp_ann = parser.add_argument_group("GFF3 annotation")
    grp_ann.add_argument("--gff3", metavar="FILE",
                         help="GFF3 annotation file")
    grp_ann.add_argument("--gff3-feature", default="gene", metavar="TYPE",
                         help="Feature type to extract from GFF3 (e.g. gene, exon, CDS)")
    grp_ann.add_argument("--gff3-id", default="ID", metavar="ATTR",
                         help="Attribute key used to name features (informational)")

    grp_out = parser.add_argument_group("Output")
    grp_out.add_argument("-o", "--output", metavar="PATH",
                         help="Output file (.png/.pdf) or directory; "
                              "omit to display interactively")
    grp_out.add_argument("--no-progress", action="store_true",
                         help="Disable tqdm progress bars")

    grp_perf = parser.add_argument_group("Performance")
    grp_perf.add_argument("-t", "--threads", type=int, default=mp.cpu_count(),
                          metavar="N", help="Worker threads")

    args = parser.parse_args()
    show_progress = not args.no_progress

    # Validate BAM files
    for bam in args.bam_files:
        if not os.path.isfile(bam):
            sys.exit(f"Error: BAM not found: {bam}")

    bam_names = [os.path.basename(b).rsplit('.', 1)[0] for b in args.bam_files]

    # ── Parse GFF3 once (shared across all BAMs) ──────────────────────────────
    intervals_dict = None
    if args.gff3:
        print(f"\nParsing GFF3: {args.gff3}", file=sys.stderr)
        print(f"  feature={args.gff3_feature!r}  id-attr={args.gff3_id!r}",
              file=sys.stderr)
        intervals_dict = parse_gff3(args.gff3, args.gff3_feature, args.gff3_id)

    # ── Per-BAM statistics ────────────────────────────────────────────────────
    all_stats = []
    for bam in args.bam_files:
        print(f"\nProcessing: {bam}", file=sys.stderr)
        all_stats.append(
            compute_read_stats(bam, args.threads, show_progress=show_progress)
        )

    # ── GC bias (optional, requires FASTA) ────────────────────────────────────
    gc_bias_all = None
    if args.fasta:
        gc_bias_all = []
        for bam in args.bam_files:
            gc_bias_all.append(
                compute_gc_bias(bam, args.fasta, args.window_size,
                                args.max_windows, args.threads, show_progress)
            )

    # ── Annotated vs unannotated coverage (optional, requires GFF3) ───────────
    ann_cov_all = None
    if intervals_dict is not None:
        ann_cov_all = []
        for bam in args.bam_files:
            ann_cov_all.append(
                compute_annotated_coverage(
                    bam, intervals_dict, args.window_size,
                    args.max_windows, args.threads, show_progress,
                )
            )

    # ── Plot ──────────────────────────────────────────────────────────────────
    out_file = _resolve_output(args.output, bam_names)
    plot_summary(
        all_stats, bam_names,
        gc_bias_all=gc_bias_all,
        ann_cov_all=ann_cov_all,
        feature_label=args.gff3_feature,
        output_file=out_file,
    )