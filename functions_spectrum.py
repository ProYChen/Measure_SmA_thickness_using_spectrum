import numpy as np
import csv
from scipy.signal import find_peaks
import xml.etree.ElementTree as ET
import os
import glob
import matplotlib.pyplot as plt

def quick_plot(path):
    arr = load_csv(path, [0, 1])
    plt.figure(figsize = (4,3))
    plt.plot(arr[:,0], arr[:,1])
    plt.xlim([350, 750])
    plt.show()

def cmbl_to_csv(input_file, output_file=None):
    """Convert a single Vernier Logger Pro .cmbl file to .csv"""

    if output_file is None:
        output_file = os.path.splitext(input_file)[0] + ".csv"

    tree = ET.parse(input_file)
    root = tree.getroot()
    datasets = root.findall("DataSet")

    if not datasets:
        print(f"  [!] No datasets found in: {input_file}")
        return False

    headers = []
    columns = []
    multiple_datasets = len(datasets) > 1

    for ds in datasets:
        ds_name = ds.findtext("DataSetName", "Unknown")
        for col in ds.findall("DataColumn"):
            col_name = col.findtext("DataObjectName", "Column")
            units = col.findtext("ColumnUnits", "")
            # Prefix with dataset name only if there are multiple datasets
            if multiple_datasets:
                header = f"{ds_name} - {col_name} ({units})" if units else f"{ds_name} - {col_name}"
            else:
                header = f"{col_name} ({units})" if units else col_name
            cells_text = col.findtext("ColumnCells", "")
            values = [v.strip() for v in cells_text.strip().splitlines() if v.strip()]
            headers.append(header)
            columns.append(values)

    if not columns:
        print(f"  [!] No data columns found in: {input_file}")
        return False

    max_rows = max(len(c) for c in columns)

    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(max_rows):
            row = [col[i] if i < len(col) else "" for col in columns]
            writer.writerow(row)

    return output_file, max_rows, len(headers)


def batch_convert(directory, output_dir=None):
    """Convert all .cmbl files in a directory to .csv"""

    cmbl_files = glob.glob(os.path.join(directory, "*.cmbl"))

    if not cmbl_files:
        print(f"No .cmbl files found in: {directory}")
        return

    # Use same directory as input if no output_dir specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(cmbl_files)} .cmbl file(s) in '{directory}'\n")

    success, failed = 0, 0

    for input_file in sorted(cmbl_files):
        filename = os.path.basename(input_file)

        if output_dir:
            output_file = os.path.join(output_dir, os.path.splitext(filename)[0] + ".csv")
        else:
            output_file = os.path.splitext(input_file)[0] + ".csv"

        try:
            result = cmbl_to_csv(input_file, output_file)
            if result:
                _, rows, cols = result
                print(f"  ✅ {filename} → {os.path.basename(output_file)}  ({rows} rows, {cols} columns)")
                success += 1
            else:
                failed += 1
        except Exception as e:
            print(f"  ❌ {filename} → Error: {e}")
            failed += 1

    print(f"\nDone: {success} converted, {failed} failed.")


def load_csv(file_path, columns):
    """
    Load selected columns from a CSV file into a numpy array.

    file_path : str
        Path to the CSV file.
    columns : list of str or list of int
        Column names (str) or indices (int) to extract.
        Can mix both, e.g. ["Wavelength (nm)", 2]
    """

    with open(file_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_cols = len(header)

        # Resolve each entry in `columns` to an integer index
        indices = []
        for col in columns:
            if isinstance(col, str):
                if col not in header:
                    raise ValueError(
                        f"Column '{col}' not found. Available columns:\n  "
                        + "\n  ".join(f"[{i}] {h}" for i, h in enumerate(header))
                    )
                indices.append(header.index(col))
            elif isinstance(col, int):
                if col < 0 or col >= n_cols:
                    raise ValueError(
                        f"Column index {col} out of range (file has {n_cols} columns)."
                    )
                indices.append(col)
            else:
                raise TypeError(f"Column selector must be str or int, got {type(col)}.")

        # Read rows and extract selected columns
        data = []
        for row in reader:
            data.append([float(row[i]) if row[i] != "" else np.nan for i in indices])

    return np.array(data, dtype=np.float64)

def find_peaks_valleys(wavelength, spectrum, prominence=0.01, distance=5,
                       wl_min=None, wl_max=None):
    """
    Find local peaks and valleys in a reflection spectrum.

    Parameters
    ----------
    wavelength : 1D array
        Wavelength axis (nm).
    spectrum : 1D array
        Reflectance or normalized intensity values.
    prominence : float
        Minimum prominence for a peak/valley to be reported.
        Increase to suppress noise-driven extrema.
    distance : int
        Minimum number of samples between consecutive peaks/valleys.
    wl_min : float or None
        Lower wavelength bound (nm). Defaults to the first wavelength value.
    wl_max : float or None
        Upper wavelength bound (nm). Defaults to the last wavelength value.

    Returns
    -------
    peaks_wl : np.ndarray
        Wavelengths (nm) of local maxima.
    valleys_wl : np.ndarray
        Wavelengths (nm) of local minima.
    peaks_idx : np.ndarray
        Sample indices of local maxima (relative to the original array).
    valleys_idx : np.ndarray
        Sample indices of local minima (relative to the original array).
    """
    wl_min = wl_min if wl_min is not None else wavelength[0]
    wl_max = wl_max if wl_max is not None else wavelength[-1]

    mask = (wavelength >= wl_min) & (wavelength <= wl_max)
    wl_crop      = wavelength[mask]
    spectrum_crop = spectrum[mask]
    orig_indices  = np.where(mask)[0]   # map back to original array indices

    if len(wl_crop) == 0:
        raise ValueError(
            f"No data points in wavelength range [{wl_min}, {wl_max}] nm. "
            f"Available range: [{wavelength[0]}, {wavelength[-1]}] nm."
        )

    local_peaks,   _ = find_peaks( spectrum_crop, prominence=prominence, distance=distance)
    local_valleys, _ = find_peaks(-spectrum_crop, prominence=prominence, distance=distance)

    peaks_idx   = orig_indices[local_peaks]
    valleys_idx = orig_indices[local_valleys]

    return (
        wavelength[peaks_idx],
        wavelength[valleys_idx],
        peaks_idx,
        valleys_idx,
    )

def measure_reflection_thickness(wavelength, spectrum, wl_min = 520, wl_max=560):

    peaks_wl, valleys_wl, peaks_idx, valleys_idx = find_peaks_valleys(
        wavelength, spectrum, prominence=0.01, distance=5,
        wl_min=520,  wl_max=560,
    )

    #print(peaks_wl)
    thickness = 2/2/(1/peaks_wl[-3] - 1/peaks_wl[-1])
    #print(thickness/1000, r'$\mu$ m')
    return thickness/1000

def analyze_reflection_files(csv_dir, bg,
                              data_col_indices, wl_min=520, wl_max=560,
                              output_txt="results.txt"):


    # ── Find all reflection CSV files ──────────────────────────────────────────
    all_csv = glob.glob(os.path.join(csv_dir, "*.csv"))
    reflection_files = sorted(
        f for f in all_csv if "reflection" in os.path.basename(f).lower()
    )

    if not reflection_files:
        print(f"No CSV files containing 'reflection' found in: {csv_dir}")
        return

    print(f"Found {len(reflection_files)} reflection file(s)\n")

    results = []   # list of (filename, mean_thickness)
    failed  = []

    for path in reflection_files:
        fname = os.path.basename(path)
        try:
            data = load_csv(path, data_col_indices)
            wavelength   = data[:, 0]
            n_spectra    = data.shape[1] - 1   # columns after wavelength

            thicknesses = []
            for i in range(n_spectra):
                spectrum = data[:, i + 1] / bg
                t = measure_reflection_thickness(
                    wavelength, spectrum, wl_min=wl_min, wl_max=wl_max
                )
                thicknesses.append(t)

            mean_t = np.mean(np.array(thicknesses))
            results.append((fname, mean_t))
            print(f"  ✅ {fname:55s}  mean thickness in micrometers = {mean_t:.4f}")

        except Exception as e:
            failed.append(fname)
            print(f"  ❌ {fname}: {e}")

    # ── Write results to txt ───────────────────────────────────────────────────
    with open(output_txt, "w") as f:
        f.write(f"{'Filename':<60}  {'Mean Thickness in micrometers'}\n")
        for fname, mean_t in results:
            f.write(f"{fname:<60}  {mean_t:.4f}\n")

    print(f"\nResults saved to: {output_txt}")
    if failed:
        print(f"Failed files ({len(failed)}): {', '.join(failed)}")
