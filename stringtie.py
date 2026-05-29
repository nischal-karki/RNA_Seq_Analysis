from subprocess import Popen, PIPE
from os import listdir, makedirs
from os.path import exists, join

if "2.2.3" not in Popen(["stringtie", "--version"], stdout=PIPE, stderr=PIPE).communicate()[0].decode():
    print("Need Stringtie version 2.2.3!")
    Popen(["conda", "install", "stringtie=2.2.3", "-y"]).wait()

# Merge the individual GTF files into a single comprehensive annotation file using stringtie's merge function.
def merge_assemblies(gtf_files, reference_genome=None, outpath=None, skip_if_present=True):
    outpath = "merged.gtf" if outpath is None else outpath
    if skip_if_present and exists(outpath):
        return outpath

    cmd = [
        "stringtie",
        "--merge",
        "-o", outpath,
        "-p", "70"
    ]
    if reference_genome:
        cmd += [ "-G", reference_genome ]
    cmd += gtf_files
    Popen(cmd).wait() # Run the merge command and wait for it to complete.
    return outpath

def build_assembly( data_dir, outdir, stringtie_params=[], reference_genome=None, skip_if_present=True):
    files = [i for i in listdir(data_dir) if i.endswith(".bam")]
    makedirs(outdir, exist_ok=True) # Create an output directory for the stringtie results if it doesn't already exist.

    cmd = [
        "stringtie", #doi:10.1038/nprot.2016.095 doi:10.1038/nbt.3122
        "--fr", # library type: stranded, first read reverse
        "-l", "BluePulse_RNAseq#", # Prefix for gene names in the output gtf file to refrence the experiment
        "-p", "2" # Number of threads to use for the stringtie process, which can speed up the assembly process by parallelizing it across multiple CPU cores.
    ] + stringtie_params
    if reference_genome:
        cmd += [ "-G", reference_genome ]
    
    processes = [ ]
    gtfs = []
    for bam_file in files:
        output_gtf = join(outdir, bam_file.replace(".bam", ".gtf")) 
        if skip_if_present and exists(output_gtf):
            continue

        actual_cmd = cmd + [join(data_dir, bam_file), "-o", output_gtf] 
        processes.append(
            Popen(actual_cmd)
        ) # Start the stringtie process for each BAM file and store the process objects in a list.
        gtfs.append(output_gtf)
        
    for process in processes:
        process.wait() # Wait for all stringtie processes to finish before proceeding.
    return gtfs

def quantify(data_dir, outdir, reference_annotation, skip_if_present=True):
    cmd = [
        "stringtie", #doi:10.1038/nprot.2016.095 doi:10.1038/nbt.3122
        "--fr", # library type: stranded, first read reverse
        "-G", reference_annotation, 
        # Use the merged GTF file as a reference annotation to guide the quantification process, which can help improve the accuracy of the expression estimates.
        "-e", # Only estimate the expression levels of the transcripts in the provided GTF file, without performing any assembly.
        "-p", "2" # Number of threads to use for the stringtie process, which can speed up the quantification process by parallelizing it across multiple CPU cores.
    ] # This builds a command template for stringtie, which will be used to generate transcript assemblies from the BAM files.
    makedirs(outdir, exist_ok=True)
    processes = []
    bam_files = [ join(data_dir, i) for i in listdir(data_dir) if i.endswith(".bam")]
    for bam_file in bam_files:
        basename = basename(bam_file)
        output_gtf = join(outdir, basename.replace(".bam", ".gtf")) 
        if skip_if_present and exists(output_gtf):
            continue
        actual_cmd = cmd + [ bam_file, "-o", output_gtf ] + [ "-A", output_gtf.replace(".gtf", ".txt") ]
        processes.append(Popen(actual_cmd))
        
    for process in processes:
        process.wait()