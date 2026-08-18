import pytest
import pandas as pd
import subprocess

import zipfile
import io

@pytest.fixture
def zip_path():
    df = {"col1": [1, 7, 9], "col2": [3, 2, 1]}
    df = pd.DataFrame(df)

    df.to_csv('raw_file.csv', index=False)
    subprocess.run(['zip', 'subzip.zip', 'raw_file.csv'])
    subprocess.run(['rm', 'raw_file.csv'])
    subprocess.run(['zip', 'myzip.zip', 'subzip.zip'])
    subprocess.run(['rm', 'subzip.zip'])

    return 'myzip.zip'

def test_recursive_unzip(zip_path):

    with open(zip_path, 'rb') as f:
        zip_bytes = f.read()

    zip_buffer = io.BytesIO(zip_bytes)

    print('unzipping unzip.zip')
    with zipfile.ZipFile(zip_buffer) as zf:
        print('unzip.zip has files:', zf.namelist())

        with zf.open('subzip.zip') as f:
            content = f.read()

    zip_bytes = content
    zip_buffer = io.BytesIO(zip_bytes)

    print('now apply recursive unzipping subzip.zip')

    with zipfile.ZipFile(zip_buffer) as zf:
        print('subzip.zip has files:', zf.namelist())

        with zf.open('raw_file.csv') as f:
            content = f.read()

    content = io.BytesIO(content)
    df = pd.read_csv(content)

    print('read raw_file.csv inside subzip')
    print(df)

    assert list(df.columns) == ['col1', 'col2']

    assert df['col1'].to_numpy().tolist() == [1, 7, 9]
    assert df['col2'].to_numpy().tolist() == [3, 2, 1]


if __name__ == "__main__":
    pytest.main()
    
    
