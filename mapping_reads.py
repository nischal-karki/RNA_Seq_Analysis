from os import makedirs, PathLike
from os.path import join, exists, isfile, getsize, dirname, basename
from subprocess import Popen, check_call, PIPE, DEVNULL
from pandas import DataFrame, read_csv, read_excel
from tqdm.auto import tqdm
from multiprocessing import current_process, Pool, managers
from threading import current_thread, Thread
import gzip


class ProgressReporter:
    def __init__(self, state_dict, event_obj):
        self.state = state_dict
        self.event = event_obj

    def update(self, value):
        self.state["progress"] = value
        self.event.set()

    def complete(self):
        self.state["completed"] = True
        self.state["progress"] = 100
        self.event.set()
class ProgressManager(managers.SyncManager):
    pass
ProgressManager.register("ProgressReporter", ProgressReporter)

class Parallel_tqdm:
    def __init__(self, func, *args, main_tqdm_kwargs=None, sub_tqdm_kwargs=None, n_workers=None):
        self.func = func
        # Zip args correctly: [(arg1_task1, arg2_task1), (arg1_task2, arg2_task2)]
        self.task_args = [list(item) for item in zip(*args)]
        self.main_kwargs = main_tqdm_kwargs or {}
        self.sub_kwargs = sub_tqdm_kwargs or {}
        self.main_kwargs.setdefault("leave", False)
        self.sub_kwargs.setdefault("leave", False)
        self.n_workers = n_workers or len(self.task_args)
        
        # Decide execution mode
        if len(self.task_args) <= 1:
            self.results = self.single()
        else:
            self.results = self.parallel()
    
    def __monitor_task__(self, pbar, state, event, main_bar_trigger=None):
        """Standardized monitor for both single and parallel tasks"""
        last_val = 0
        while True:
            event.wait()
            event.clear()
            
            curr = state.get("progress", 0)
            delta = curr - last_val
            
            if state.get("completed", False):
                pbar.n = self.sub_kwargs["total"]
                pbar.refresh()
                pbar.close()
                if main_bar_trigger:
                    main_bar_trigger.update(1)
                return
            
            if delta > 0:
                pbar.update(delta)
                last_val = curr
            

    def single(self):
        import threading
        event = threading.Event()
        state = {"progress": 0, "completed": False}
        
        self.sub_kwargs.setdefault("total", 100)
        pbar = tqdm(**self.sub_kwargs)
        reporter = ProgressReporter(state, event)
        monitor_thread = Thread(target=self.__monitor_task__, args=(pbar, state, event), daemon=True)
        monitor_thread.start()
        result = self.func(*self.task_args[0], reporter)
        monitor_thread.join()
        return result

    def parallel(self):
        n_tasks = len(self.task_args)
        main_bar = tqdm(total=n_tasks, **self.main_kwargs)
        
        self.sub_kwargs.setdefault("total", 100)
        with ProgressManager() as manager:
            if not isinstance( self.sub_kwargs.get("desc"), (list, tuple, type({}.keys()), type({}.values())) ):
                descs = [f"{self.sub_kwargs.get('desc', 'Task')} {i+1}" for i in range(n_tasks)]
            else:
                descs = self.sub_kwargs.get("desc")
            self.sub_kwargs.pop("desc", None)
            sub_bars = [tqdm(position=i+1, desc=descs[i], **self.sub_kwargs)
                        for i in range(n_tasks)]
            threads, reporters = [], []
            for i in range(n_tasks):
                state = manager.dict({"progress": 0, "completed": False})
                event = manager.Event()
                reporter = manager.ProgressReporter(state, event)
                reporters.append(reporter)
                t = Thread(target=self.__monitor_task__, args=(sub_bars[i], state, event, main_bar), daemon=True)
                threads.append(t)
                t.start()
            with Pool(processes=self.n_workers) as pool:
                results = pool.starmap(self.func, [(*args, reporter) for args, reporter in zip(self.task_args, reporters)])
            for t in threads:
                t.join()
        return results

def __map_reads_worker__( query: str | PathLike, output_path: str | PathLike, magicblast_kwargs: dict[str,str], recalculate=False, progress: ProgressReporter | None = None):
    if not recalculate and exists(output_path):
        if current_process().name == "MainProcess" and current_thread() == "MainThread":
            print(f"""Output {output_path} already exists. Skipping mapping for {query}.
                  If you want to remap, set recalculate=True or delete the existing file.""")
        if progress:
            progress.complete()
        if not exists(output_path + ".bai"):
            check_call(["samtools", "index", output_path ], stderr=DEVNULL)
        return
    magicblast_cmd = ["magicblast" ] + [i for k, v in magicblast_kwargs.items() for i in (f"-{k}", str(v))]
    with gzip.open(query, "rb") as f_in:
        magicblast_process = Popen(magicblast_cmd, stdin=PIPE, stdout=PIPE, stderr=PIPE)
        pysam_sort = Popen(["samtools", "sort", "-o", output_path ], 
                           stdin=magicblast_process.stdout, stderr=DEVNULL)
        chunk_size = 1024**2 * 50
        total_size = getsize(query) * 2
        bytes_processed = 0
        for chunk in iter(lambda: f_in.read(chunk_size), b''):
            magicblast_process.stdin.write(chunk)
            bytes_processed += len(chunk)
            if progress:
                progress.update( int((bytes_processed / total_size) * 100) )
        magicblast_process.stdin.close()
        magicblast_process.wait()
        pysam_sort.wait()
    check_call(["samtools", "index", output_path ], stderr=DEVNULL)
    if progress:
        progress.complete()

def map_reads(genome: str | PathLike, queries: str | PathLike | list[str] | list[PathLike], output_location: str | PathLike | list[str] | list[PathLike], recalculate=False, **magicblast_kwargs):
    if isinstance(queries, (str,PathLike) ):
        queries = [queries]
    magicblast_kwargs.update({"query": "-", "infmt": "fastq", "outfmt": "sam"})
    if isfile(genome):
        magicblast_kwargs["subject"] = genome
    else:
        magicblast_kwargs["db"] = genome
    magicblast_kwargs.setdefault("num_threads", 5)
    if isinstance(output_location, (str, PathLike)):
        makedirs(output_location, exist_ok=True)
        output_paths = [ join(output_location, basename(query)) for query in queries ]
        output_paths = [ path.replace(".fastq.gz", ".bam").replace(".fastq", ".bam") for path in output_paths ]
    else:
        assert len(output_location) == len(queries), "Output location list must match the number of queries"
        [ makedirs(dirname(output_loc), exist_ok=True) for output_loc in output_location ]
        output_paths = output_location
    return Parallel_tqdm(
        __map_reads_worker__,
        queries,
        output_paths,
        [magicblast_kwargs]*len(queries),
        [recalculate]*len(queries),
        main_tqdm_kwargs={"desc": "Mapping reads", "unit": "files"},
        sub_tqdm_kwargs={"desc": [ f"Mapping {basename(query)}" for query in queries ], "unit": "% of file read", "total":100},
        n_workers=8
    ).results

def read_gene_id_info(geneome_annotation, extra_annotation=None, extra_annotation_read_kwargs={"skiprows":[0,1]}):
    """
    Reads gene ID information from a genome annotation file and optionally joins it with extra annotation data.

    Args:
        geneome_annotation (str): Path to the genome annotation file. The file should contain gene information
            with fields such as "ID=gene_", "proteinId=", and "product_name".
        extra_annotation (str, optional): Path to an Excel file containing additional annotation data. Defaults to None.
        extra_annotation_read_kwargs (dict, optional): Keyword arguments to pass to `pandas.read_excel` when reading
            the extra annotation file. Defaults to {"skiprows": [0, 1]}.

    Returns:
        pandas.DataFrame: A DataFrame containing the following columns:
            - "proteinId": The protein ID associated with each gene.
            - "protein_name": The product name associated with each gene.
            If `extra_annotation` is provided, the DataFrame will also include:
            - "pathway": Pathway information from the extra annotation file.
            - "pathway_class": Pathway class information from the extra annotation file.
        The index of the DataFrame is set to "Gene_id".

    Notes:
        - The function assumes that the genome annotation file is in a specific format where gene information
            can be extracted using the "ID=gene_", "proteinId=", and "product_name" fields.
        - The extra annotation file should contain a column named "Gene ID" that can be mapped to the "Gene_id"
            format used in the genome annotation file.
        - Rows in the extra annotation file with fewer than 12 non-NA values are dropped.
    """
    protein_ids = {}
    protein_name = {}
    with open(geneome_annotation) as f:
        for line in f:
            if "ID=gene_" in line:
                gene_id = line.find("gene_")
                gene_id = line[gene_id:].split(";")[0]
                protein_ids[gene_id] = line.find("proteinId=")
                protein_ids[gene_id] = line[protein_ids[gene_id]:].split(";")[0].split("=")[1]
                protein_name[gene_id] = line.find("product_name")
                protein_name[gene_id] = line[protein_name[gene_id]:].split(";")[0].split("=")[1]
    geneid_map = DataFrame(
        {"proteinId": protein_ids,
        "protein_name":protein_name}
    )
    geneid_map.index.name = "Gene_id"
    if extra_annotation:
        annotations = read_excel(extra_annotation,**extra_annotation_read_kwargs)
        annotations["Gene_id"] = annotations["Gene ID"].map(lambda x: f"gene_{x.split('|')[-1]}" if isinstance(x,str) else x)
        annotations = annotations.set_index("Gene_id").dropna(thresh=12)
        geneid_map = geneid_map.join(annotations[["pathway","pathway_class"]])
    return geneid_map

def load_counts_csv(filename: str | PathLike, columns: int | list[int] = None, indexes: int | list[int] | None = None):
    if current_process().name == "MainProcess" and current_thread() == "MainThread":
        print(f"Loading counts from {filename}\nIf this is not intended, make sure to delete file {filename} or provide a different path or set recalculate to True.")
    if not isinstance(columns, (int, list)):
        columns = 0
    elif isinstance(columns, list):
        columns_names = None
        if all(map(isinstance, columns, [str]*len(columns))):
            columns = list(range(len(columns)))
        if not all(map(isinstance, columns, [int]*len(columns))):
            raise ValueError("All elements in columns list must be integers or strings.")
    if not isinstance(indexes, (int, list)):
        indexes = 0
        index_names = None
    elif isinstance(indexes, list):
        if all(map(isinstance, indexes, [str]*len(indexes))):
            index_names = indexes
            indexes = list(range(len(indexes)))
        elif not all(map(isinstance, indexes, [int]*len(indexes))):
            raise ValueError("All elements in indexes list must be integers or strings.")
    csv = read_csv( filename, index_col=indexes, header=columns )
    csv.columns.names = columns_names
    csv.index.names = index_names
    return csv
