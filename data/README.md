# Datasets

The audio data are **not included** in this repository. Download each dataset from its official source and place it as shown below.

| Dataset | Reference | Where to get it |
|---|---|---|
| MIMII (pump; −6, 0, +6 dB) | Purohit et al., DCASE Workshop 2019 | Official MIMII page on Zenodo |
| MIMII-DG (fan, bearing, valve, slider) | Dohi et al., DCASE Workshop 2022 | Official MIMII-DG page on Zenodo |
| Bojnord induction-motor sound dataset | <ADD CITATION> | <ADD LINK> |

## Expected layout

```text
DATA_ROOT/
├── mimii/
│   ├── -6_dB_pump/
│   ├── 0_dB_pump/
│   └── 6_dB_pump/
├── mimii_dg/
│   ├── fan/
│   ├── bearing/
│   ├── valve/
│   └── slider/
└── bojnord/
    └── <class folders, .wav files only>
```

Set `DATA_ROOT` in the first cell of each notebook.

## Splits

The notebooks create the development pool and the locked test set once (stratified by machine ID or section and class) and save the file lists. Use the saved lists to reproduce the exact splits of the paper.
