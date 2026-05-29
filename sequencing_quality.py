from os.path import join, exists, basename
from os import listdir, makedirs
from subprocess import Popen, DEVNULL
from hashlib import md5
from tqdm.auto import tqdm
from tqdm.contrib.concurrent import process_map

def __md5__(filepath):
    return md5(open(filepath, "rb").read()).hexdigest()
def fasta_checksums(data_dir, checksum_file):
    checksums = open(checksum_file).read().strip().split("\n")
    passed = True
    precalc_md5s, filenames = zip(*(line.split() for line in checksums if line.strip()))
    precalc_md5s, filepaths = zip(*[(md5, join(data_dir, filename)) for md5, filename in zip(precalc_md5s, filenames) if exists(join(data_dir, filename))])
    md5s = process_map(__md5__, filepaths, desc="Calculating MD5 checksums", max_workers=80)
    for file_md5, pre_calc_md5, filepath in zip(md5s, precalc_md5s, filepaths):
        if file_md5 != pre_calc_md5:
            print(f"MD5 checksum mismatch for {basename(filepath)}: expected {pre_calc_md5}, got {file_md5}")
            passed = False
    if passed:
        print("All files passed the MD5 checksum test!")
    return passed

def fastqc(data_dir, outdir):
    makedirs(outdir, exist_ok=True)
    processes = []
    for files in listdir(data_dir):
        if files.endswith(".fastq") or files.endswith(".fastq.gz"):
            # Skip if FastQC report already exists
            if exists(join( outdir, basename(files).split(".",1)[0] + "_fastqc.zip" )):
                continue
            filepath = join(data_dir, files)
            processes.append( Popen(["fastqc", "-o", outdir, "-q", filepath], stdout=DEVNULL, stderr=DEVNULL) )

    # Wait for all FastQC processes to complete
    for p in tqdm(processes, desc="Running FastQC", total=len(processes)):
        p.wait()
    Popen( ["multiqc", "--outdir", join(outdir, "MultiQC"), outdir, "--interactive", "--export"], stdout=DEVNULL, stderr=DEVNULL ).wait()
    print(f"FastQC analysis completed for all files. Files are saved in {outdir}.")
