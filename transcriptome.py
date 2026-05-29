from os import PathLike, system, remove
from os.path import basename
from sys import stdout
from typing import TextIO
try:
    from extract_seq_from_genome_based_on_gff_feature import index_fasta_file
except ImportError:
    def index_fasta_file(genome_file: str | PathLike, output: str | PathLike = None):
        import pysam
        if output is None:
            output = genome_file + ".fai"
        pysam.faidx(genome_file, output)

def make_transcriptome(genome_fasta: str | PathLike, gff_file: str | PathLike, out_file: str | PathLike | TextIO = stdout):
    """
    Generates a transcriptome FASTA file from a genome FASTA file and a GFF annotation file.
    Args:
        genemoe_fasta (str | PathLike): Path to the genome FASTA file.
        gff_file (str | PathLike): Path to the GFF annotation file.
        out_file (str | PathLike | TextIO, optional): Path to the output transcriptome FASTA file or a writable file-like object.
            Defaults to stdout.
    Raises:
        FileNotFoundError: If the genome FASTA file or GFF file does not exist.
        IOError: If there is an error reading or writing files.
    Notes:
        - This function uses the `gffread` command-line tool to extract transcript sequences from the genome FASTA file
          based on the annotations in the GFF file.
        - The function maps mRNA IDs to their corresponding gene IDs using the GFF file and updates the transcript headers
          in the output FASTA file accordingly.
        - Temporary files are created during the process and should be managed appropriately.
    Example:
        make_transcriptome("genome.fasta", "annotations.gff", "transcriptome.fasta")
    """

    # Make a transcript fasta files for mapping
    tmp_file = basename(genome_fasta) + ".transcriptome.tmp"
    system( f"gffread  -g {genome_fasta} -w {tmp_file} --w-nocds --t-adopt --gene2exon -M {gff_file}" )

    mRNA_to_gene = open(gff_file).readlines()
    mRNA_to_gene = { 
        g.split("ID=")[1].split(";")[0].strip():g.split("Parent=")[1].split(";")[0].strip() 
        for g in mRNA_to_gene 
        if "Parent=gene_" in g and "ID=mRNA" in g 
    }
    transcript = open(tmp_file).readlines()

    if isinstance(out_file, (str,PathLike)):
        file = open(out_file, "w")

    for line in transcript:
        if ">" in line:
            line = ">" + mRNA_to_gene[line[1:].strip()] + "\n"
        file.write(line)

    if isinstance(out_file, (str,PathLike)):
        file.close()
        index_fasta_file( genome_file=out_file, output=out_file + ".fai" )
    remove(tmp_file)
    

def modify_transcriptome(transcriptome: str | PathLike, modifications: str | PathLike, out_file: str | PathLike | TextIO = stdout, line_length: int = 70):
    """
    Modifies a transcriptome file by replacing specific sequences with new sequences 
    provided in a modifications file. The modified transcriptome is written to an 
    output file or standard output.
    Args:
        transcriptome (str | PathLike): Path to the input transcriptome file. 
            This file contains sequences in FASTA format.
        modifications (str | PathLike): Path to the file containing new sequences 
            to replace existing ones. The file should be in FASTA format.
        out_file (str | PathLike | TextIO, optional): Path to the output file where 
            the modified transcriptome will be written. If not provided, the output 
            will be written to standard output.
        line_length (int, optional): The maximum line width for the output sequences.
            Defaults to 70 characters.
    Raises:
        FileNotFoundError: If the transcriptome or modifications file does not exist.
        KeyError: If there are unmatched sequences in the modifications file that 
            do not exist in the transcriptome.
    Notes:
        - The sequences in the modifications file should have the same identifiers 
          as those in the transcriptome file for proper replacement.
        - The output sequences are formatted to have a maximum line width of 70 
          characters.
        - Any unmatched sequences in the modifications file will be appended to 
          the end of the output.
    Example:
        modify_transcriptome(
            transcriptome="input.fasta",
            modifications="modifications.fasta",
            out_file="output.fasta"
        )
    """
    
    transcript = open(transcriptome).readlines()
    new_transcripts = {}
    for line in transcript:
        if ">" in line:
            id = line.strip()
            new_transcripts[id] = []
        else:
            lines = [ line.strip()[i:i+line_length] for i in range(0, len(line.strip()), line_length) ]
            new_transcripts[id] += lines

    with open(modifications) as file:
        for line in file:
            if ">" in line:
                id = line.strip()
                new_transcripts[id] = []
            else:
                lines = [ line.strip()[i:i+line_length] for i in range(0, len(line.strip()), line_length) ]
                new_transcripts[id] += lines
    new_transcripts = { id: "\n".join(seq) for id, seq in new_transcripts.items() }

    
    if isinstance(out_file, (str,PathLike)):
        file = open(out_file, "w")
    file.write( "\n".join( [ f"{id}\n{seq}" for id, seq in new_transcripts.items() ] ) )

    if isinstance(out_file, (str,PathLike)):
        file.close()
        index_fasta_file( genome_file=out_file, output=out_file + ".fai" )