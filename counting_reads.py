from os import PathLike
from tqdm.auto import tqdm
from multiprocessing import Pool, managers, cpu_count
from threading import Thread
from concurrent.futures import ProcessPoolExecutor, as_completed
from pysam import AlignmentFile
from numpy import ndarray, zeros
from os.path import basename
from bx.intervals.intersection import IntervalTree
from copy import deepcopy
from collections import defaultdict
def list_in_defaultdict():
    return defaultdict(list)
def set_in_defaultdict():
    return defaultdict(set)

class dummy_futures:
    def __init__(self, func, *args, **kwargs):
        self.func = func
        self.args = args
        self.kwargs = kwargs
    def __enter__(self):
        pass
    def __exit__(self):
        pass
    def result(self):
        return self.func(*self.args, **self.kwargs)

class CountingReads:
    def __init__(self, mapped_read: str | PathLike, gff3_annotation: str | PathLike = None, overlap_fraction=0.2,  progress_bar=True, parallel=True, n_workers=None):
        self.mapped_read = mapped_read
        self.gff_annotation_file = gff3_annotation
        self.annotation_filter = "gene"
        self.identifier = "ID"
        self.update_gene_locations()
        self.overlap_fraction = overlap_fraction
        self._counts = None
        self._coverages = None
        self._multimapped = None
        self._query_total = {}
        self.progress = progress_bar
        self.parallel = parallel
        self.n_workers = n_workers or max(1, cpu_count())
        self._current_state = self.state
    
    def save_obj(self, fname):
        import pickle
        with open(fname, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_obj(fname):
        import pickle
        with open(fname, "rb") as f:
            return pickle.load(f)

    @property
    def state(self):
        return set( map(str, [ self.mapped_read, self.gff_annotation_file, self.annotation_filter, self.identifier ]) )

    @property
    def gene_locations(self):
        if self._current_state != self.state:
            self.update_gene_locations()
        return self._gene_locations
    
    def update_gene_locations(self):
        gene_locations = defaultdict(dict)
        if not self.gff_annotation_file:
            gene_locations = { chrom: { chrom:(0, ref_len) } for chrom, ref_len in zip(self.aln_file.references, self.aln_file.lengths) }
        else:
            with open(self.gff_annotation_file) as f:
                
                for line in f:
                    if line.startswith("#"):
                        continue
                    parts = line.strip().split("\t")
                    if len(parts) < 9:
                        continue
                    chrom, source, feature_type, start, end, score, strand, phase, attributes = parts
                    if feature_type != self.annotation_filter:
                        continue
                    attributes = attributes.replace('"',"").replace(" ","=").split(";")
                    for attr in attributes:
                        name, value = attr.split("=", 1)
                        if name == self.identifier:
                            gene_id = value
                    gene_locations[chrom][gene_id] = sorted((int(start)-1, int(end)-1))
        self._gene_locations = gene_locations
        self._gene_contig_lookup = { gene: chrom for chrom in gene_locations for gene in gene_locations[chrom] }
        self._gene_lengths = { gene: (locs[1]-locs[0]) for gl in gene_locations.values() for gene, locs in gl.items() }
    
    @property
    def aln_file(self):
        return AlignmentFile(self.mapped_read, "rb")

    def get_gene_location(self, gene=None):
        if gene is None:
            return {gene:(chrom, start, stop) for chrom in self.gene_locations for gene, (start, stop) in self.gene_locations[chrom].items() }
        self.update_gene_locations()
        if gene not in self._gene_contig_lookup:
            raise ValueError(f"Gene {gene} not found in annotation. Please check your annotation file and identifier.")
        chrom = self._gene_contig_lookup[gene]
        return chrom, *self.gene_locations[chrom][gene]

    @staticmethod
    def _counts_and_mm_chromosome_level(aln_file_path, chrom, gene_locations, min_frac=0.2, coverage=False):
        aln_file = AlignmentFile(aln_file_path, "rb")
        counts = {}
        if coverage:
            coverages = {}
        multimapped = defaultdict(set_in_defaultdict)
        tree = IntervalTree()
        
        for gene, (start, stop) in gene_locations.items():
            tree.add(start, stop, (start, stop, gene))
            # Ensure array length matches the coordinate system perfectly
            counts[gene] = 0.
            if coverage:
                coverages[gene] = zeros(stop - start, float)

        # Ensure your BAM is indexed (.bai) or fetch will yield 0 reads
        try:
            reads = aln_file.fetch(chrom)
        except ValueError:
            # Fallback if chromosome names have mismatching prefixes (e.g., "chr1" vs "1")
            alt_chrom = chrom.replace("chr", "") if "chr" in chrom else f"chr{chrom}"
            try:
                reads = aln_file.fetch(alt_chrom)
            except ValueError:
                return counts, multimapped

        for read in reads:
            if read.flag & (4 | 2048):  # Skip unmapped and supplementary alignments
                continue
                
            blocks = read.get_blocks()
            gene_blocks = defaultdict(list)
            
            for block in blocks:
                # Find overlapping genes
                for g_start, g_stop, gene in tree.find(*block):
                    # Calculate the exact overlapping window boundaries
                    overlap_start = max(block[0], g_start)
                    overlap_end = min(block[1], g_stop)
                    
                    if overlap_end > overlap_start:
                        overlap_len = overlap_end - overlap_start
                        # Check if overlap satisfies your minimum fraction criteria
                        if overlap_len >= min_frac * read.query_length:
                            # Store structural relative coordinates safely
                            rel_start = overlap_start - g_start
                            rel_end = overlap_end - g_start
                            gene_blocks[gene].append((rel_start, rel_end))

            if not gene_blocks:
                continue

            # Handle Multimapped Reads
            if read.has_tag("NH") and read.get_tag("NH") > 1:
                for gene, rel_boundaries in gene_blocks.items():
                    indices = []
                    for rel_boundary in rel_boundaries:
                        indices.append(rel_boundary)
                    if indices:
                        multimapped[read.query_name][gene].add( (tuple(indices), read.query_name) )
                continue

            # Handle Unique Reads
            total = sum(r_end - r_start for g_blks in gene_blocks.values() for r_start, r_end in g_blks)
            if total == 0:
                continue
                
            for gene, rel_boundaries in gene_blocks.items():
                for r_start, r_end in rel_boundaries:
                    if coverage:
                        coverages[gene][r_start:r_end] += 1
                    counts[gene] += (r_end - r_start) / total
        if coverage:
            return counts, coverages, multimapped  
        return counts, multimapped

    
    def update_counts_converages(self, which):
        if self._current_state != self.state:
            self._counts = None
            self._coverages = None
            self._multimapped = None
        if (which == "coverages" and self._coverages) or (which == "counts" and self._counts):
            return
        
        if which not in ["counts", "coverages"]:
            raise ValueError("We can only update counts or coverages.")
        which = which == "coverages"

        gene_locations = self.gene_locations
        if which:
            coverages = { gene: zeros(stop-start, float) for chrom in gene_locations for gene, (start, stop) in gene_locations[chrom].items() }
        counts = defaultdict(float)
        multimapped = defaultdict(set_in_defaultdict)
        if self.parallel:
            p = ProcessPoolExecutor(self.n_workers)
            futures = {
                p.submit(
                    self._counts_and_mm_chromosome_level,
                    aln_file_path=self.mapped_read,
                    chrom=chrom,
                    gene_locations=gene_locations[chrom],
                    min_frac=self.overlap_fraction,
                    coverage=which
                )
                for chrom in gene_locations
            }
            looped_object = as_completed(futures)
        else:
            futures = {
                dummy_futures(
                    self._counts_and_mm_chromosome_level,
                    aln_file_path=self.mapped_read,
                    chrom=chrom,
                    gene_locations=gene_locations[chrom],
                    min_frac=self.overlap_fraction,
                    coverage=which
                )
                for chrom in gene_locations
            }
            looped_object = futures
        if self.progress:
            looped_object = tqdm(looped_object, total=len(futures), desc=f"Calculating unique {'coverages' if which else 'counts'} for {basename(self.mapped_read)}", unit="contigs", leave=False)
        
        for future in looped_object:
            if which:
                chrom_counts, chrom_coverages, chrom_multimapped = future.result()
                for gene in chrom_counts:
                    counts[gene] += chrom_counts[gene]
                    coverages[gene] += chrom_coverages[gene]
            else:
                chrom_counts, chrom_multimapped = future.result()
                for gene in chrom_counts:
                    counts[gene] += chrom_counts[gene]
            for query in chrom_multimapped:
                for gene in chrom_multimapped[query]:
                    multimapped[query][gene].update(chrom_multimapped[query][gene])
        
        self._merge_multimapped(multimapped)
        if self.parallel:
            p.shutdown()
            
        if which:
            self._coverages = coverages
        self._counts = counts

    def _merge_multimapped(self, multimapped:dict[str, dict[str,ndarray]]):
        if self._multimapped is None:
            self._multimapped = defaultdict(set_in_defaultdict)
        for query in multimapped:
            for gene in multimapped[query]:
                self._multimapped[query][gene].update(multimapped[query][gene])
                # print(multimapped[query][gene], self._multimapped[query][gene])
    
    @property
    def unique_counts(self):
        if self._current_state == self.state and self._counts:
            return self._counts
        raise AttributeError("Unique counts not calculated yet. Please call update_counts_converages('counts') before accessing unique_counts.")
    
    @property
    def unique_coverages(self):
        if self._current_state == self.state and self._coverages:
            return self._coverages
        raise AttributeError("Unique counts not calculated yet. Please call update_counts_converages('counts') before accessing unique_counts.")
    
    @staticmethod
    def factor_multimapped(counts, gene_lengths, multimapped, coverages):
        which = coverages is not None
        total = sum( counts[gene] / gene_lengths[gene] for gene in multimapped )
        for gene, blocks in multimapped.items():
            if total == 0:
                weight = 1 / sum( 1/gene_lengths[gene] for gene in multimapped )
            else:
                weight = (counts[gene]/gene_lengths[gene]) / total
            if which:
                for block, _ in blocks:
                    for start, end in block:
                        coverages[gene][start:end] += weight
            else:
                counts[gene] += weight
        return coverages if which else counts
    
    @staticmethod
    def _parallelized_factor_multimapped(multimapped, counts, gene_lengths, coverages=None):
        new_counts = deepcopy(counts)
        for query, gene_blocks in multimapped.items():
            new_counts.update(
                CountingReads.factor_multimapped(counts, gene_lengths, gene_blocks, coverages)
            )
        return new_counts

    def get_counts_or_coverage(self, multimapped_correction=True, which="counts"):
        if self._current_state != self.state:
            self._counts = None
            self._coverages = None
        if which == "coverages" and not self._coverages:
            self.update_counts_converages("coverages")
        elif not self._counts:
            self.update_counts_converages("counts")
        counts = deepcopy(self.unique_counts)
        coverages = deepcopy(self.unique_coverages) if which == "coverages" else None
        if multimapped_correction:
            if self.parallel:
                kwargs = []
                for i, (query, gene_dict) in enumerate(self._multimapped.items()):
                    if i % (len(self._multimapped)//80) == 0:
                        kwargs.append(
                            {
                                "counts": {},
                                "gene_lengths": {},
                                "multimapped": {},
                                "coverages": {} if which == "coverages" else None
                            }
                        )
                    kwargs[-1]["multimapped"][query] = gene_dict
                    for gene in gene_dict:
                        kwargs[-1]["counts"][gene] = self.unique_counts[gene]
                        kwargs[-1]["gene_lengths"][gene] = self._gene_lengths[gene]
                        if which == "coverages":
                            kwargs[-1]["coverages"][gene] = self.unique_coverages[gene]
                p = ProcessPoolExecutor(self.n_workers)
                futures = [
                    p.submit( self._parallelized_factor_multimapped, **kw )
                    for kw in kwargs
                ]
                looped_object = as_completed(futures)
            else:
                futures = (
                    dummy_futures(
                        self.factor_multimapped,
                        counts={gene:self.unique_counts[gene] for gene in gene_dict},
                        gene_lengths={gene:self._gene_lengths[gene] for gene in gene_dict},
                        multimapped=gene_dict,
                        coverages={gene:self.unique_coverages[gene] for gene in gene_dict} if which == "coverages" else None
                    )
                    for query, gene_dict in self._multimapped.items()
                )
                looped_object = futures
            if self.progress:
                looped_object = tqdm(looped_object, total=len( kwargs if self.parallel else self._multimapped), desc=f"Applying multimapped weights for {basename(self.mapped_read)}", unit="queries", leave=False)
            for future in looped_object:
                if which == "coverages":
                    cov = future.result()
                    for gene in coverages:
                        coverages[gene] += cov.get(gene, 0)
                else:
                    cnt = future.result()
                    for gene in counts:
                        counts[gene] += cnt.get(gene, 0)
            if self.parallel:
                p.shutdown()
        return coverages if which == "coverages" else counts

    def get_counts(self, multimapped_correction=True):
        return self.get_counts_or_coverage(multimapped_correction, which="counts")
    def get_coverages(self, multimapped_correction=True):
        return self.get_counts_or_coverage(multimapped_correction, which="coverages")