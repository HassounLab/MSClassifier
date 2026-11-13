import matplotlib.pyplot as plt

def get_extension(file_path):
    """Obtains extension ending from a file path"""
    return file_path.split('.')[-1]

def check_extension(ext):
    """Images are required to be .tif or .eps"""
    if ext[0] == '.':
        raise Exception('provided extension ext shuold remove leading ".", i.e. provided "tif" not ".tif"')
    if ext not in ['tif', 'eps', 'jpeg']:
        raise Exception(f'ext = {ext} is not supported formats : {"tif", "eps", "jpeg"}')

    return True

def save_figure(file_path):
    ext = get_extension(file_path)
    check_extension(ext)

    if ext == 'tif':
        plt.savefig(file_path, dpi=350, format='tiff')
    elif ext == 'eps':
        plt.savefig(file_path, dpi=350, format='eps')
    elif ext == 'jpeg':
        plt.savefig(file_path, dpi=350, format='jpeg')
