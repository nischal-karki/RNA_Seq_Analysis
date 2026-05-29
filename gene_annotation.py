#!/usr/bin/env python3
"""
GO Annotation Pipeline for mRNA Fragments
Requirements: Biopython, requests, pandas, goatools
Install: pip install biopython requests pandas goatools
"""

import os
import sys
import subprocess
import pandas as pd
from Bio import SeqIO, SeqFeature, Seq, SeqRecord
from Bio.Blast import NCBIWWW, NCBIXML
import requests
import gzip
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
import json

class GOAnnotator:
    def __init__(self, output_dir="go_annotations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Databases
        self.uniprot_url = "https://rest.uniprot.org/uniprotkb/search"
        self.go_obo_url = "http://purl.obolibrary.org/obo/go.obo"
        self.sprot_db = "uniprot_sprot"  # Path to local Swiss-Prot BLAST database
        
    def splice_mrna(self, gtf_file, fasta_file):
        """Extract spliced mRNA sequences from genomic FASTA and GTF annotation"""
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord

        # Open genomic FASTA
        genome = SeqIO.parse( fasta_file, "fasta" )
        genome = { record.id: record.seq for record in genome }
        
        # Parse GTF to get exon coordinates
        transcripts = {}
        print(gtf_file)
        with open(gtf_file) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 9:
                    continue
                chrom, source, feature, start, end, score, strand, frame, attributes = parts
                transcript_id = [
                   x.split()[1] for x in attributes.strip().split(";") if x.strip().startswith("transcript_id")
                ]
                if feature == "exon" and transcript_id:
                    transcript_id = transcript_id[0].strip('"')
                    attributes = "; ".join( i for i in attributes.strip().split(";") if not ( i.strip().startswith("transcript_id") or i.strip().startswith("exon_number") ) )
                    transcripts[transcript_id] = transcripts.get(transcript_id, [attributes]) + [(chrom, int(start), int(end), strand)]
                
        # Extract spliced sequences
        records = []
        for transcript_id, exons in transcripts.items():
            attributes = exons.pop(0)  # Get attributes from first exon
            exons.sort(key=lambda x: x[1])
            chrom = exons[0][0]
            strand = exons[0][3]
            seq = Seq("".join([str(genome[chrom][exon[1]-1:exon[2]]) for exon in exons]))
            if strand == "-":
                seq = seq.reverse_complement()
            record = SeqRecord(seq, id=transcript_id, description=attributes)
            records.append(record)
        SeqIO.write(records, os.path.join(self.output_dir, "spliced_mrna.fasta"), "fasta")
        return os.path.join(self.output_dir, "spliced_mrna.fasta")
        
    def translate_mrna(self, fasta_file, output_file=None):
        Warning("Assuming longest ORF is the correct one, which may not always be true.")
        proteins = [] 
        test = 0
        for seq in SeqIO.parse(fasta_file, "fasta"):
            three_prots = []
            for j in range(3):
                seq_len = len(seq) - len(seq) % 3 
                if seq_len+j > len(seq):
                    seq_len = seq_len + j - 3
                else:
                    seq_len = seq_len + j
                three_prots.append( seq[j:seq_len] )
            three_prots = [ str(i.translate().seq) for i in three_prots ]
            three_prots = [ i.split("*") for i in three_prots ]
            three_prots = [ "M" + j.split("M",1)[1] + "*" for i in three_prots for j in i if "M" in j ]
            three_prots.sort(key=len, reverse=True)
            try:
                proteins.append( SeqRecord.SeqRecord(Seq.Seq(three_prots[0]), id=seq.id, description=seq.description) )
            except IndexError:
                pass
        if not output_file:
            output_file = os.path.join(self.output_dir, "translated_proteins.fasta")
        SeqIO.write(proteins, output_file, "fasta")
        return output_file
    
    def run_local_blast(self, protein_file):
        """
        Run local BLASTP against UniProt Swiss-Prot database
        Requires: makeblastdb and blastp installed, and Swiss-Prot database
        """
        if not self.sprot_db:
            raise ValueError("Swiss-Prot database path not provided")
        
        output_file = os.path.join(self.output_dir, "local_blast_results.xml")
        
        print(f"Running local BLASTP against Swiss-Prot database: {self.sprot_db}")
        
        # Check if blastp is available
        try:
            subprocess.run(["blastp", "-version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("ERROR: blastp not found. Please install BLAST+ suite.")
            print("Install with: sudo apt-get install ncbi-blast+  (Ubuntu)")
            print("Or: conda install -c bioconda blast  (Conda)")
            sys.exit(1)
        
        # Check if database exists in $BLASTDB env or current directory
        db_files = os.environ.get("BLASTDB", "").split(os.pathsep) + [os.getcwd()]
        db_files = [os.path.join(d, f"{self.sprot_db}.phr") for d in db_files] + \
                    [os.path.join(d, f"{self.sprot_db}.pin") for d in db_files] + \
                    [os.path.join(d, f"{self.sprot_db}.psq") for d in db_files]
        if not any(os.path.exists(f) for f in db_files):
            print(f"ERROR: Swiss-Prot BLAST database not found at {self.sprot_db}")
            print("Please create the database first:")
            print(f"run_makeblastdb uniprot_sprot.fasta uniprot_sprot prot")
            print(f"run_makeblastdb is a helper script found in ~/bin to make sure that the $BLASTDB variable is updated.")
            sys.exit(1)
        
        # BLAST command
        cmd = [
            "blastp",
            "-db", self.sprot_db,
            "-query", protein_file,
            "-out", output_file,
            "-outfmt", "5",  # XML format
            "-evalue", "1e-5",
            "-num_alignments", "3",
            "-num_threads", "70"  # Adjust based on your system
        ]
        
        try:
            print("Running BLASTP...")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"BLAST completed successfully")
            return output_file
            
        except subprocess.CalledProcessError as e:
            print(f"ERROR: BLAST failed with exit code {e.returncode}")
            print(f"STDERR: {e.stderr}")
            return None
        except Exception as e:
            print(f"ERROR: Unexpected error during BLAST: {e}")
            return None
    
    def parse_blast_results(self, blast_file, format="diamond"):
        """Parse BLAST results and extract UniProt IDs"""
        uniprot_ids = defaultdict(list)
        
        if format == "xml" and os.path.exists(blast_file):
            with open(blast_file) as f:
                blast_records = NCBIXML.parse(f)
                for record in blast_records:
                    for alignment in record.alignments[:3]:  # Top 3 hits
                        uniprot_id = alignment.hit_def.split("|")[1] if "|" in alignment.hit_def else alignment.hit_def
                        uniprot_ids[record.query].append(uniprot_id)
        
        return uniprot_ids
    
    def fetch_go_terms(self, uniprot_ids):
        """Fetch GO terms from UniProt REST API"""
        url = "https://rest.uniprot.org/idmapping/run"
        payload = {
            "from": "UniProtKB_AC-ID",
            "to": "UniProtKB",
            "ids": " ".join([uid for ids in uniprot_ids.values() for uid in ids])
        }
        response = requests.post(url, data=payload)
        if response.status_code == 200:
            job_id = response.json().get("jobId")
        else:
            raise Exception(f"UniProt ID mapping failed: {response.text}")
        
        # Check job status
        status_url = f"https://rest.uniprot.org/idmapping/status/{job_id}"
        while True:
            status_response = requests.get(status_url).json()
            if "results" in status_response:
                break
            elif "failedIds" in status_response:
                raise Exception(f"UniProt ID mapping failed for IDs: {status_response['failedIds']}")
            print(f"Waiting for UniProt ID mapping to complete...\n{status_url}\r\r", end="")
            time.sleep(5)

        # Fetch results
        result_url = f"https://rest.uniprot.org/idmapping/uniprotkb/results/{job_id}"
        result_response = requests.get(result_url).json()
        uniprot_id_to_go = { result["from"]:{ i["id"] for i in result["to"]["uniProtKBCrossReferences"] if i["database"] == "GO"} for result in result_response["results"] }
        gene_id_to_go = {
            query: set().union(*[uniprot_id_to_go.get(uid, set()) for uid in uids]) 
            for query, uids in uniprot_ids.items()
        }
        {
                                "id": term,
                                "category": self._get_go_category(term),
                                "evidence": "IEA",  # Electronic annotation
                                "source": "InterProScan"
                            }
        return gene_id_to_go

    
    def run_interproscan(self, protein_file):
        """Run InterProScan for domain-based GO annotation"""
        output_file = os.path.join(self.output_dir, "interproscan_results.tsv")
        
        # This requires InterProScan to be installed
        cmd = [
            "interproscan_update/interproscan-5.77-108.0/interproscan.sh",
            "-i", protein_file,
            "-o", output_file,
            "-f", "tsv",
            "-goterms",
            "-pa",
            "-dp",
            "-appl", "pfam"
        ]
        
        try:
            print("Running InterProScan...")
            subprocess.run(cmd, check=True, capture_output=True)
            return self.parse_interproscan(output_file)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print("InterProScan not found or failed.")
            print(e)
            return {}
    
    def parse_interproscan(self, interpro_file):
        """Parse InterProScan results"""
        go_annotations = defaultdict(list)
        
        if os.path.exists(interpro_file):
            df = pd.read_csv(interpro_file, sep='\t', header=None)
            
            for _, row in df.iterrows():
                if len(row) > 13 and pd.notna(row[13]):  # GO terms column
                    seq_id = row[0]
                    go_terms = str(row[13]).split('|')
                    
                    for term in go_terms:
                        if term.startswith('GO:'):
                            go_annotations[seq_id].append({
                                "id": term,
                                "category": self._get_go_category(term),
                                "evidence": "IEA",  # Electronic annotation
                                "source": "InterProScan"
                            })
        
        return go_annotations
    
    def _get_go_category(self, go_id):
        """Simple mapping of GO ID to category"""
        # In practice, use GO OBO file for accurate mapping
        if go_id.startswith('GO:'):
            num = int(go_id[3:])
            if num < 1000000:  # Rough heuristic
                return "biological_process"
            elif num < 2000000:
                return "molecular_function"
            else:
                return "cellular_component"
        return "unknown"
    
    def merge_annotations(self, *annotation_dicts):
        """Merge annotations from multiple sources"""
        merged = defaultdict(set)
        
        for ann_dict in annotation_dicts:
            for seq_id, annotations in ann_dict.items():
                # Avoid duplicates
                for ann in annotations:
                    merged[seq_id].add(ann)
        
        return merged
    
    def save_annotations(self, annotations, output_file=None):
        """Save annotations to CSV and JSON"""
        if not output_file:
            output_file = os.path.join(self.output_dir, "go_annotations")
        
        # Save as CSV
        csv_data = []
        for seq_id, go_terms in annotations.items():
            for term in go_terms:
                csv_data.append({
                    "sequence_id": seq_id,
                    "go_id": term["id"],
                    "go_term": term.get("term", ""),
                    "category": term.get("category", ""),
                    "evidence": term.get("evidence", ""),
                    "source": term.get("source", "UniProt")
                })
        
        df = pd.DataFrame(csv_data)
        df.to_csv(f"{output_file}.csv", index=False)
        
        # Save as JSON
        with open(f"{output_file}.json", "w") as f:
            json.dump(annotations, f, indent=2)
        
        # Save summary
        summary_file = os.path.join(self.output_dir, "annotation_summary.txt")
        with open(summary_file, "w") as f:
            f.write(f"Total sequences annotated: {len(annotations)}\n")
            f.write(f"Total GO annotations: {sum(len(v) for v in annotations.values())}\n")
            
            # Count by category
            categories = defaultdict(int)
            for terms in annotations.values():
                for term in terms:
                    categories[term.get("category", "unknown")] += 1
            
            f.write("\nAnnotations by category:\n")
            for category, count in categories.items():
                f.write(f"  {category}: {count}\n")
        
        print(f"Annotations saved to {output_file}.csv and {output_file}.json")
        print(f"Summary saved to {summary_file}")
        
        return df
    
    def create_gaf_file(self, annotations, output_file=None):
        """Create GO Annotation File (GAF) format"""
        if not output_file:
            output_file = os.path.join(self.output_dir, "annotations.gaf")
        
        with open(output_file, "w") as f:
            # Write GAF header
            f.write("!gaf-version: 2.2\n")
            f.write("!Generated by GO Annotation Pipeline\n")
            
            for seq_id, go_terms in annotations.items():
                for term in go_terms:
                    # GAF 2.2 format
                    fields = [
                        "UniProt",  # DB
                        seq_id,  # DB Object ID
                        seq_id,  # DB Object Symbol
                        "NOT",  # Qualifier (placeholder)
                        term["id"],  # GO ID
                        "PMID:000000",  # DB:Reference (placeholder)
                        term.get("evidence", "IEA"),  # Evidence Code
                        "",  # With (or) From
                        term.get("category", "P"),  # Aspect
                        "",  # DB Object Name
                        "",  # DB Object Synonym
                        "protein",  # DB Object Type
                        "taxon:0",  # Taxon
                        "",  # Date
                        "",  # Assigned By
                        "",  # Annotation Extension
                        ""   # Gene Product Form ID
                    ]
                    f.write("\t".join(fields) + "\n")
        
        print(f"GAF file saved to {output_file}")
        return output_file
    
    def run_pipeline(self, genome_fasta, annotions):
        """Complete annotation pipeline"""
        print(f"Starting GO annotation for {genome_fasta}")
        
        # Step 1: Generate mRNA and translate mRNA to protein
        print("\n1. a) Extracting spliced mRNA sequences...")
        mrna_fasta = self.splice_mrna(annotions, genome_fasta)
        print("\n1. b) Translating mRNA sequences...")
        protein_file = self.translate_mrna(mrna_fasta)
        protein_file = "test/translated_proteins.fasta"  # Use pre-translated proteins for testing
        
        # Step 2: Run DIAMOND BLAST
        # print("\n2. Running sequence similarity search...")
        # blast_file = self.run_local_blast(protein_file)
        blast_file = "test/local_blast_results.xml"  # Use pre-computed BLAST results for testing
        
        # Step 3: Parse results and get UniProt IDs
        print("\n3. Parsing BLAST results...")
        uniprot_ids = self.parse_blast_results(blast_file, format="xml")
                
        # Step 4: Fetch GO terms from UniProt
        print("\n4. Fetching GO annotations from UniProt...")
        uniprot_annotations = self.fetch_go_terms(uniprot_ids)
        
        # Step 5: Run InterProScan (optional)
        print("\n5. Running InterProScan for domain-based annotation...")
        interpro_annotations = self.run_interproscan(protein_file)
        
        # Step 6: Merge annotations
        print("\n6. Merging annotations from all sources...")
        all_annotations = self.merge_annotations(uniprot_annotations, interpro_annotations)
        
        # Step 7: Save results
        print("\n7. Saving results...")
        df = self.save_annotations(all_annotations)
        
        # Step 8: Create GAF file
        print("\n8. Creating GAF format file...")
        self.create_gaf_file(all_annotations)
        
        print("\n=== Annotation Complete ===")
        print(f"Annotated {len(all_annotations)} sequences with {df.shape[0]} GO terms")
        
        return all_annotations, df

def main():
    """Main function to run the pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="GO Annotation Pipeline for mRNA Fragments")
    parser.add_argument("input_fasta", help="Input genomic FASTA file")
    parser.add_argument("gtf_file", help="Input GTF file with gene annotations")
    parser.add_argument("-o", "--output", default="go_annotations", 
                       help="Output directory (default: go_annotations)")
    parser.add_argument("-d", "--diamond_db", help="Path to DIAMOND database")
    
    args = parser.parse_args()
    
    # Check input file
    if not os.path.exists(args.input_fasta):
        print(f"Error: Input file {args.input_fasta} not found")
        sys.exit(1)
    
    # Run pipeline
    annotator = GOAnnotator(output_dir=args.output)
    annotations, df = annotator.run_pipeline(args.input_fasta, args.gtf_file)
    
    # Print sample annotations
    print("\n=== Sample Annotations ===")
    for seq_id, terms in list(annotations.items())[:3]:
        print(f"\n{seq_id}:")
        for term in terms[:5]:  # Show first 5 terms
            print(f"  {term['id']} - {term.get('term', '')} ({term.get('category', '')})")

if __name__ == "__main__":
    main()