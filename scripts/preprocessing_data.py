'''Module for organizing the photos we got to transform them into dataloaders.

Creates the dataset 'SatImgset', that we are going to use in order to train the models used in the project.
'''
import re
import json
import torch
import tqdm
import polars as pl
import numpy as np
import warnings

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from download_ortofotos import latlon_to_utm

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}

class SatImgset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform


    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            arr = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)

        if self.transform is not None:
            tensor = self.transform(tensor)
        
        return (tensor, self.labels[idx])


def get_image_labels(dir_data_tiles, dir_courts_json, dir_csv_path):

    #tiles_path = Path(dir_data_tiles)
    json_path = Path(dir_courts_json)
    df = pl.read_csv(dir_csv_path)
    df = df.with_columns(pl.lit(0, dtype=pl.Int8).alias("label"))

    '''
    # Folder names are the starting easting (E) of each tile column
    folders = sorted(
        (int(p.name), p) for p in tiles_path.iterdir()
        if p.is_dir() and p.name.isdigit()
    )
    folder_keys = [key for key, _ in folders]

    def find_folder(easting):
        """Return the folder whose key is <= easting and less than the next key."""
        easting = int(easting)
        if easting < folder_keys[0]:
            raise ValueError("Easting out of bounds (too small)")
        index = bisect_right(folder_keys, easting) - 1
        return folders[index][1]

    def find_file(folder, northing):
        """Return the file whose M is <= northing and less than the next M."""
        files = []
        for f in folder.iterdir():
            match = FILE_PATTERN.match(f.name)
            if match:
                files.append((int(match.group(2)), f))
        files.sort()

        keys = [m for m, _ in files]
        index = bisect_right(keys, int(northing)) - 1
        if index < 0:
            raise ValueError("Northing out of bounds (too small)")
        return files[index][1]
    '''

    count = 0
    coords = []
    results = []

    with json_path.open('r', encoding='utf-8') as f:
            json_data = json.load(f)['elements']

    for data in tqdm.tqdm(json_data, desc="Creating Labels"):
        if data['tags']['sport'] != 'tennis':
            continue
        try:
            lat, lon = data['lat'], data['lon']
        except KeyError:
            lat, lon = data['center']['lat'], data['center']['lon']

        coords.append([lat, lon])
        count += 1

        east, north = latlon_to_utm(lat, lon)

        try:
            '''folder = find_folder(east)
            file = find_file(folder, north)
            path = folder + file'''

            condition = (
                (pl.col("e_min") <= east) & (east < pl.col("e_max")) &
                (pl.col("n_min") <= north) & (north < pl.col("n_max"))
            )

            df = df.with_columns(
                pl.when(condition)
                .then(1)
                .otherwise(pl.col("label"))
                .alias("label")
            )

        except ValueError as e:
            print(f"skipped id={data.get('id')}: {e}")
            continue

    labels_path = f"{dir_csv_path}_labels"
    df.write_csv(labels_path)

    print(f"Tiles com quadra: {df['label'].sum()} de {df.height}")
    print(f"Labels salvos em: {labels_path}")
    return labels_path

def load_labels(dir_courts_json, dir_csv_path):

    labels_path = Path(f'{dir_csv_path}_labels')

    # generate the labels file only if it does not exist yet
    if not labels_path.exists():
        get_image_labels(None, dir_courts_json, dir_csv_path)

    base_dir = str(Path(dir_csv_path).parent)

    df = pl.read_csv(labels_path)
    df = df.with_columns(
        pl.concat_str(
            [pl.lit(base_dir), pl.col("arquivo")],
            separator="/",
        ).alias("path")
    )

    return df

def create_dataset(df, transform=None):
    return SatImgset(df['path'].to_list(),df['label'].to_list(),transform=transform)

def create_dataloader(dataset, batch_size=32, shuffle=False, sampler=None, num_workers=0, **kwargs):
    """Return a DataLoader over the dataset built by create_dataset."""
    if shuffle == True and sampler is not None: #ignore the shuffle
        warnings.warn('Cannot use shuffle and sampler at the same time when creating the dataset, the shuffle has been ignored.')
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, **kwargs)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=num_workers, **kwargs)

