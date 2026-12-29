"""Load documented UCI measurement matrices for the covariance benchmark."""

from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import load_breast_cancer, load_svmlight_file


CACHE = Path(gettempdir()) / "functional-methods-uci"
UCI = "https://archive.ics.uci.edu/static/public"


def archive(dataset_id, filename, digest):
    cached = CACHE / f"{dataset_id}.zip"
    data = cached.read_bytes() if cached.is_file() else b""
    if sha256(data).hexdigest() != digest:
        with urlopen(f"{UCI}/{dataset_id}/{filename}", timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"UCI archive {dataset_id} differs from the benchmark snapshot")
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, suffix=".zip", delete=False) as staging:
            staging.write(data)
        Path(staging.name).replace(cached)
    return ZipFile(BytesIO(data))


def load_measurements():
    with archive(374, "appliances+energy+prediction.zip",
                 "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a") as data:
        with data.open("energydata_complete.csv") as file:
            # Keep measured channels. Skip the timestamp, target and two random columns.
            energy = np.loadtxt(TextIOWrapper(file), delimiter=",", quotechar='"',
                                skiprows=1, usecols=range(2, 27))

    with archive(224, "gas+sensor+array+drift+dataset.zip",
                 "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4") as data:
        batches = [load_svmlight_file(BytesIO(data.read(f"Dataset/batch{i}.dat")), n_features=128)[0]
                   for i in range(1, 11)]
        gas = np.vstack([batch.toarray() for batch in batches])

    with archive(464, "superconductivty+data.zip",
                 "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e") as data:
        with data.open("train.csv") as file:
            materials = np.loadtxt(TextIOWrapper(file), delimiter=",", quotechar='"',
                                   skiprows=1, usecols=range(81))

    return {
        "Building energy": energy,
        "Cell imaging": load_breast_cancer().data,
        "Gas sensing": gas,
        "Materials": materials,
    }
