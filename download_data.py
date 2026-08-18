import subprocess
import os


def get_new_file(store_path, from_url):
    if not os.path.exists(store_path) or os.path.getsize(store_path) == 0:
        subprocess.run(['wget', '-O', store_path, from_url])
    else:
        print(f'{store_path} already exists, skipping download')


def unzip_file(zip_path, sentinel_path):
    if not os.path.exists(sentinel_path):
        subprocess.run(['unzip', '-n', zip_path])
    else:
        print(f'{zip_path} already extracted, skipping unzip')


def unzip_and_remove(zip_path):
    subprocess.run(['unzip', zip_path])
    subprocess.run(['rm', zip_path])


def gunzip_and_rename(gz_path, final_path):
    if not os.path.exists(final_path):
        subprocess.run(['gunzip', gz_path])
        csv_path = gz_path.replace('.gz', '')
        if csv_path != final_path:
            subprocess.run(['mv', csv_path, final_path])
    else:
        print(f'{final_path} already exists, skipping gunzip')


# --- Zenodo project data ---
get_new_file('project_data.zip', 'https://zenodo.org/records/19054749/files/project_data.zip?download=1')
unzip_file('project_data.zip', 'data/msgym/MassSpecGym.tsv')

# --- CANOPUS structures ---
os.makedirs('data/canopus_spec', exist_ok=True)
get_new_file('data/canopus_spec/structures.csv.gz', 'https://bio.informatik.uni-jena.de/wp-content/uploads/2020/04/structures.csv.gz')
gunzip_and_rename('data/canopus_spec/structures.csv.gz', 'data/canopus_spec/structures.tsv')

# --- ClassyFire OBO ---
get_new_file('ChemOnt_2_1.obo.zip', 'http://classyfire.wishartlab.com/system/downloads/1_0/chemont/ChemOnt_2_1.obo.zip')
unzip_and_remove('ChemOnt_2_1.obo.zip')

# --- MassSpecGym ---
os.makedirs('data/msgym', exist_ok=True)
get_new_file('data/msgym/cands_formula.json', 'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/molecules/MassSpecGym_retrieval_candidates_formula.json?download=true')
get_new_file('data/msgym/MassSpecGym.tsv', 'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym.tsv?download=true')
