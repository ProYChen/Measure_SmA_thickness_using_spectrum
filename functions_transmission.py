import numpy as np
from functions_JonesMatrix1D import jms_spectrum

def load_alpha_file(file_path):
    
    filenames = []
    alphas    = []

    with open(file_path) as f:
        for i, line in enumerate(f):
            parts = line.split()        # splits on any whitespace / multiple tabs
            if len(parts) < 2:
                continue                # skip header and blank lines
            if parts[0].lower() == "filename":
                continue                # skip header row
            filenames.append(parts[0])
            alphas.append(float(parts[1]))

    return filenames, np.array(alphas, dtype=np.float64)

def squareloss(x0, alpha, no, ne, wavelengths, I, flag_showprocess = False):
    A, L, d2 = x0
    d1 = (L - d2) / (np.pi / 2) * alpha
    I_pred = A * jms_spectrum(L, d1, d2, alpha, np.pi / 2, 0, wavelengths, no, ne)
    loss = np.sum(np.square(I - I_pred))
    if flag_showprocess:
        print(f"  A: {A:.6f}  L: {L:.6f}  d2: {d2:.6f}  loss: {loss:.6f}")
    return loss

def fit_single(path, alpha_deg, bg,
               no, ne,
               wl_min, wl_max,
               L0=25e-6, d20=24e-6,
               flag_showprocess=False,
               flag_saveplot = False):
               
    fname = os.path.splitext(os.path.basename(path))[0]

    print(f"\n{'='*65}")
    print(f"File : {fname}   alpha = {alpha_deg:.2f}°")
    print(f"{'='*65}")

    data = load_csv(path, [0, 1, 3, 5])

    wavelength = data[:, 0]
    alpha_rad  = alpha_deg / 180 * np.pi

    mask              = (wavelength >= wl_min) & (wavelength <= wl_max)
    wavelength_masked = wavelength[mask] / 1e9

    fig, ax = plt.subplots(figsize=(4, 3))

    repeat_params = []

    for i in range(3):
        spectrum        = data[:, i + 1] / bg
        spectrum_masked = spectrum[mask]

        ax.plot(wavelength_masked * 1e9, spectrum_masked, lw=0.8, alpha=0.6,
                label=f"repeat {i+1}")

        #print(f"\n  Repeat {i+1}:")
        rv = minimize(
            squareloss,
            x0=(1.0, L0, d20),
            args=(alpha_rad, no, ne, wavelength_masked, spectrum_masked, flag_showprocess),
            method="Nelder-Mead",
        )
        repeat_params.append(rv.x)

    # ── Average across repeats ─────────────────────────────────────────────────
    params_arr = np.array(repeat_params)
    A, L, d2   = params_arr.mean(axis=0)
    d1         = (L - d2) / (np.pi / 2) * alpha_rad

    print(f"\n  Mean → A={A:.6f}  L={L:.10f}  d1={d1:.10f}  d2={d2:.10f}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    I_pred = A * jms_spectrum(L, d1, d2, alpha_rad, np.pi / 2, 0,
                              wavelength_masked, no, ne)
    ax.plot(wavelength_masked * 1e9, I_pred, "k--", lw=1.2, label="fit (mean)")
    ax.set_xlim([wl_min, wl_max])
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Normalized Intensity")
    ax.set_title(fname[:30], fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    if flag_saveplot:
        plt.savefig("./figures/" + fname + ".png", dpi=300)
    plt.show()

    return A, L, d1, d2

def fit_single_save(path, alpha_deg, bg, no, ne, wl_min, wl_max,
                    json_path, L0=25e-6, d20=24e-6, flag_showprocess=False, flag_saveplot = False):
    """
    Convenience wrapper: run fit_single and immediately update the JSON file.
    Use this to manually refit a single bad result after a batch run.
    """
    fname = os.path.splitext(os.path.basename(path))[0]
    A, L, d1, d2 = fit_single(path, alpha_deg, bg, no, ne,
                               wl_min, wl_max, L0, d20, flag_showprocess, flag_saveplot)
    update_result(json_path, fname, alpha_deg, A, L, d1, d2)
    return A, L, d1, d2

def fit_all(alpha_file, csv_dir, bg,
            no, ne,
            wl_min, wl_max,
            L0=25e-6, d20=24e-6,
            json_path="fitting_results.json",
            flag_showprocess=False,
            flag_saveplot = False):

    csv_filenames, alphas = load_alpha_file(alpha_file)

    # Load any existing results so previous good fits are not overwritten
    results = load_results(json_path)
    failed  = []

    for fname, alpha_deg in zip(csv_filenames, alphas):
        path = f"{csv_dir}/{fname}.csv"
        try:
            A, L, d1, d2 = fit_single(
                path             = path,
                alpha_deg        = alpha_deg,
                bg               = bg,
                no               = no,
                ne               = ne,
                wl_min           = wl_min,
                wl_max           = wl_max,
                L0               = L0,
                d20              = d20,
                flag_showprocess = flag_showprocess,
                flag_saveplot    = flag_saveplot,
            )
            results[fname] = {
                "alpha_deg" : alpha_deg,
                "A"         : A,
                "L"         : L,
                "d1"        : d1,
                "d2"        : d2,
            }
        except Exception as e:
            print(f"  ❌ {fname}: {e}")
            failed.append(fname)

    save_results(results, json_path)

    print(f"\n{'='*65}")
    print(f"Saved {len(results)} results to: {json_path}")
    if failed:
        print(f"Failed ({len(failed)}): {', '.join(failed)}")


def save_results(results, json_path):

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} entries to {json_path}")
 
 
def load_results(json_path):

    if not os.path.exists(json_path):
        return {}
    with open(json_path) as f:
        return json.load(f)
 
 
def update_result(json_path, fname, alpha_deg, A, L, d1, d2):

    results = load_results(json_path)
    results[fname] = {
        "alpha_deg" : alpha_deg,
        "A"         : A,
        "L"         : L,
        "d1"        : d1,
        "d2"        : d2,
    }
    save_results(results, json_path)
    print(f"  Updated: {fname}")
 
 
def export_txt(json_path, txt_path):
    """
    Export the JSON results to a human-readable fixed-width text file.
    """
    results = load_results(json_path)
    if not results:
        print("No results to export.")
        return
 
    col_w  = 55
    header = (f"{'Filename':<{col_w}}  {'alpha_deg':>10}  "
              f"{'A':>12}  {'L':>18}  {'d1':>18}  {'d2':>18}")
    sep    = "-" * len(header)
 
    with open(txt_path, "w") as f:
        f.write(header + "\n")
        f.write(sep    + "\n")
        for fname, p in results.items():
            f.write(
                f"{fname:<{col_w}}  {p['alpha_deg']:>10.2f}  "
                f"{p['A']:>12.6f}  {p['L']:>18.10e}  "
                f"{p['d1']:>18.10e}  {p['d2']:>18.10e}\n"
            )
    print(f"Exported {len(results)} entries to {txt_path}")


def plot_fits_from_json(json_path, csv_dir, bg,
                        no, ne, wl_min, wl_max):
                        
    results = load_results(json_path)

    if not results:
        print("No results found in JSON file.")
        return

    for fname, p in results.items():
        path = f"{csv_dir}/{fname}.csv"

        try:
            data = load_csv(path, [0, 1, 3, 5])
        except Exception as e:
            print(f"❌ Could not load {fname}: {e}")
            continue

        wavelength        = data[:, 0]
        mask              = (wavelength >= wl_min) & (wavelength <= wl_max)
        wavelength_masked = wavelength[mask] / 1e9

        alpha_deg = p["alpha_deg"]
        alpha_rad = alpha_deg / 180 * np.pi
        A, L, d1, d2 = p["A"], p["L"], p["d1"], p["d2"]

        I_pred = A * jms_spectrum(L, d1, d2, alpha_rad, np.pi / 2, 0,
                                  wavelength_masked, no, ne)

        fig, ax = plt.subplots(figsize=(4, 3))

        colors = ["tab:blue", "tab:orange", "tab:green"]
        for i in range(3):
            spectrum        = data[:, i + 1] / bg
            spectrum_masked = spectrum[mask]
            ax.plot(wavelength_masked * 1e9, spectrum_masked,
                    color=colors[i], lw=0.8, alpha=0.6, label=f"repeat {i+1}")

        ax.plot(wavelength_masked * 1e9, I_pred,
                "k--", lw=1.2, label="fit (mean)")

        ax.set_xlim([wl_min, wl_max])
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Normalized Intensity")
        ax.set_title(fname[:30], fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        plt.tight_layout()
        plt.savefig(fname + "_fitted.png", dpi=300)
        plt.show()
        print(f"✅ {fname}  (α={alpha_deg:.2f}°  A={A:.4f}  "
              f"L={L:.4e}  d1={d1:.4e}  d2={d2:.4e})")

