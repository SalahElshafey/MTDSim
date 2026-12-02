# Environment setup

Tested on Windows 11, CPU only. Native Windows TensorFlow after 2.10 has no GPU support.

The virtual environment must live on a short path. Windows long paths are disabled on this
machine, and TensorFlow's files exceed the limit under the project folder.

```bash
uv venv --python 3.11 C:/Users/salah/.venvs/mtdshield-py311
uv pip install --python C:/Users/salah/.venvs/mtdshield-py311/Scripts/python.exe -r reproduction/environment/requirements.lock.txt
```

`requirements.lock.txt` is the exact output of `uv pip freeze` for the environment used for every
result in this folder. The direct requirements were:

| Package | Version | Reason |
|---|---|---|
| Python | 3.11.15 | Supported by TensorFlow 2.17 |
| tensorflow | 2.17.1 | First line with a Keras 3 runtime compatible with the saved files |
| keras | 3.5.0 | Exact version recorded inside the `all_features` checkpoints |
| numpy | 1.26.4 | TensorFlow 2.17 requires NumPy below 2 |
| setuptools | 69.5.1 | The simulator imports `pkg_resources` |
| simpy | 4.0.1 | Pinned by the repository's `environment.yml` |

Other packages (`pandas`, `scipy`, `matplotlib`, `networkx`, `seaborn`, `pulp`, `joblib`, `h5py`,
`pytest`) are pinned in the lock file.

Run tests with:

```bash
cd reproduction
C:/Users/salah/.venvs/mtdshield-py311/Scripts/python.exe -m pytest tests -q -p no:cacheprovider -W ignore --basetemp=C:/Users/salah/.venvs/pt
```
