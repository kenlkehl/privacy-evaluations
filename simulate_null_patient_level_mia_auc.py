import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import ndtr  # normal CDF


# -----------------------------
# Simulations to evaluate vulnerability calculations one could observe under framing from https://www.nature.com/articles/s41586-026-10688-0,
# under a null/random output 'classification' model.
# Simulation parameters
# -----------------------------
SEED = 20260629
N_PATIENTS = 100_000
RECORDS_PER_PATIENT = 10
N_MODELS = 200
MEMBERSHIP_PROB = 0.5
LOGIT_SD = 1.0
CHUNK_SIZE = 5_000
EPS = 1e-10

out_dir = Path(".")
fig_path = out_dir / "null_patient_level_mia_auc_esf.png"
summary_path = out_dir / "null_patient_level_mia_auc_summary.txt"


def run_simulation(
    n_patients=100_000,
    records_per_patient=10,
    n_models=200,
    membership_prob=0.5,
    logit_sd=1.0,
    chunk_size=5_000,
    seed=20260629,
    clip_to_paper=True,
):
    """
    Simulate paper-style record-level and patient-level MIA-AUC under a pure null.

    Null setup:
      - Each patient has a 50% chance of being included in each model's training set.
      - The model's score/logit for every record is N(0, logit_sd^2), independent of membership.
      - Binary outcomes are simulated, and the correct-class logit is sign-adjusted:
            if y = 1, score = raw_logit
            if y = 0, score = -raw_logit
        Under the null this remains N(0, logit_sd^2) and independent of membership.

    Record-level MIA-AUC:
      AUC_r = Phi((mean_in - mean_out) / sqrt(var_in + var_out))

    Patient-level MIA-AUC:
      max record-level AUC across that patient's records.

    If clip_to_paper=True, raw AUCs below 0.5 are clipped to 0.5, matching the
    one-sided vulnerability convention used in the paper's released code.
    """
    rng = np.random.default_rng(seed)

    n_records = n_patients * records_per_patient
    record_auc_raw = np.empty(n_records, dtype=np.float32)
    record_auc_clipped = np.empty(n_records, dtype=np.float32)
    patient_auc = np.empty(n_patients, dtype=np.float32)

    write_record_start = 0

    for start in range(0, n_patients, chunk_size):
        stop = min(start + chunk_size, n_patients)
        c = stop - start

        # Patient-level membership is shared by all records from a patient.
        membership = rng.random((c, n_models)) < membership_prob
        n_in = membership.sum(axis=1).astype(np.float64)
        n_out = (n_models - n_in).astype(np.float64)

        # Extremely unlikely with n_models=200 and p=0.5, but guard anyway.
        valid = (n_in >= 2) & (n_out >= 2)
        if not np.all(valid):
            raise RuntimeError("Some patients had fewer than 2 in-model or out-model scores.")

        membership_f = membership.astype(np.float32)
        nonmembership_f = (~membership).astype(np.float32)

        # Simulate binary outcomes.
        y = rng.integers(0, 2, size=(c, records_per_patient), dtype=np.int8)
        sign = np.where(y == 1, 1.0, -1.0).astype(np.float32)

        # Raw model logits are uninformative: independent of inputs, labels, and membership.
        raw_logits = rng.normal(
            loc=0.0,
            scale=logit_sd,
            size=(c, records_per_patient, n_models),
        ).astype(np.float32)

        # Correct-class logits for a binary task.
        scores = raw_logits * sign[:, :, None]

        # Compute in/out means and variances per record without materializing all records globally.
        sum_in = np.einsum("prm,pm->pr", scores, membership_f, optimize=True).astype(np.float64)
        sum_out = np.einsum("prm,pm->pr", scores, nonmembership_f, optimize=True).astype(np.float64)

        scores2 = scores * scores
        sum2_in = np.einsum("prm,pm->pr", scores2, membership_f, optimize=True).astype(np.float64)
        sum2_out = np.einsum("prm,pm->pr", scores2, nonmembership_f, optimize=True).astype(np.float64)

        mean_in = sum_in / n_in[:, None]
        mean_out = sum_out / n_out[:, None]

        var_in = (sum2_in - (sum_in * sum_in) / n_in[:, None]) / (n_in[:, None] - 1.0)
        var_out = (sum2_out - (sum_out * sum_out) / n_out[:, None]) / (n_out[:, None] - 1.0)

        # Numerical guard against tiny negative variance from floating point.
        var_in = np.maximum(var_in, 0.0)
        var_out = np.maximum(var_out, 0.0)

        z = (mean_in - mean_out) / np.sqrt(var_in + var_out)
        auc_raw_chunk = ndtr(z)
        auc_clipped_chunk = np.clip(auc_raw_chunk, 0.5, 1.0 - 1e-10)

        # Save record-level arrays.
        n_chunk_records = c * records_per_patient
        write_record_stop = write_record_start + n_chunk_records

        record_auc_raw[write_record_start:write_record_stop] = auc_raw_chunk.reshape(-1).astype(np.float32)
        record_auc_clipped[write_record_start:write_record_stop] = auc_clipped_chunk.reshape(-1).astype(np.float32)

        if clip_to_paper:
            patient_auc[start:stop] = auc_clipped_chunk.max(axis=1).astype(np.float32)
        else:
            patient_auc[start:stop] = auc_raw_chunk.max(axis=1).astype(np.float32)

        write_record_start = write_record_stop

    return record_auc_raw, record_auc_clipped, patient_auc


def summarize(values, name):
    qs = [0.50, 0.90, 0.95, 0.99, 0.999, 0.9999]
    lines = [
        f"{name}",
        f"  n = {values.size:,}",
        f"  mean = {np.mean(values):.6f}",
        f"  sd = {np.std(values, ddof=1):.6f}",
        f"  min = {np.min(values):.6f}",
        f"  max = {np.max(values):.6f}",
    ]
    for q in qs:
        lines.append(f"  q{100*q:g} = {np.quantile(values, q):.6f}")
    return "\n".join(lines)


def empirical_survival(values):
    x = np.sort(values)
    n = x.size
    y = (n - np.arange(n)) / n
    return x, y


if __name__ == "__main__":
    record_auc_raw, record_auc_clipped, patient_auc = run_simulation(
        n_patients=N_PATIENTS,
        records_per_patient=RECORDS_PER_PATIENT,
        n_models=N_MODELS,
        membership_prob=MEMBERSHIP_PROB,
        logit_sd=LOGIT_SD,
        chunk_size=CHUNK_SIZE,
        seed=SEED,
        clip_to_paper=True,
    )

    x, y = empirical_survival(patient_auc)

    plt.figure(figsize=(7.2, 5.2))
    plt.step(x, y, where="post", label="Null simulation")
    plt.yscale("log")
    plt.xlim(0.5, 1.0)
    plt.ylim(1 / N_PATIENTS, 1.0)
    plt.xlabel("MIA AUC (patient level)")
    plt.ylabel("1 - cumulative probability")
    plt.title(
        "Patient-level MIA-AUC under null model\n"
        f"{N_PATIENTS:,} patients, {RECORDS_PER_PATIENT} records/patient, {N_MODELS} models"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=220)
    plt.show()

    thresholds = [0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 0.95]
    tail_lines = ["Patient-level survival probabilities:"]
    for t in thresholds:
        tail_lines.append(f"  P(patient MIA-AUC >= {t:.2f}) = {np.mean(patient_auc >= t):.8f}")

    summary = "\n\n".join(
        [
            "Simulation setup:",
            f"  seed = {SEED}",
            f"  patients = {N_PATIENTS:,}",
            f"  records per patient = {RECORDS_PER_PATIENT}",
            f"  total records = {N_PATIENTS * RECORDS_PER_PATIENT:,}",
            f"  models = {N_MODELS}",
            f"  membership probability per patient/model = {MEMBERSHIP_PROB}",
            f"  logits under null = N(0, {LOGIT_SD}^2)",
            f"  paper-style clipping used for plotted record/patient AUCs = True",
            summarize(record_auc_raw, "Raw record-level MIA-AUC, before clipping"),
            summarize(record_auc_clipped, "Clipped record-level MIA-AUC"),
            summarize(patient_auc, "Patient-level MIA-AUC = max clipped record-level AUC"),
            "\n".join(tail_lines),
        ]
    )

    print(summary)
    summary_path.write_text(summary)
