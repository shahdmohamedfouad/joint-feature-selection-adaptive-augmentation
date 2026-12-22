"""Assemble the final report from the members' sections (Member 3).

    python -m scripts.assemble_report

Edit SECTIONS so the file names match what each member delivers. A missing
section is marked in the report and listed on screen.
"""

from pathlib import Path

REPORTS = Path("docs/reports")
ANALYSIS = Path("results/phase3_ppo_mappo/analysis/ablation.md")
SECTIONS = [
    ("Environment, Optimization and System (Member 1)", "phase3_system.md"),
    ("DQN and QMIX (Member 2)", "phase3_dqn_qmix.md"),
    ("PPO and MAPPO (Member 3)", "phase3_ppo_mappo.md"),
    ("Agents, Augmentation and Baselines (Member 4)", "phase3_agents.md"),
    ("Data, Reward and Evaluation (Member 5)", "phase3_evaluation.md"),
    ("Explainable AI (Member 6)", "phase3_xai.md"),
]


def shift_headings(text):
    """Push a section's headings one level down (code blocks untouched)."""
    lines, in_code = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        lines.append("#" + line if line.startswith("#") and not in_code else line)
    return "\n".join(lines)


def assemble():
    parts = ["# Joint Feature Selection and Adaptive Data Augmentation: Final Report", ""]
    missing = []
    for number, (title, name) in enumerate(SECTIONS, 1):
        path = REPORTS / name
        parts += [f"## {number}. {title}", ""]
        body = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        if not body:
            missing.append(name)
            parts += [f"**TODO: section not delivered ({name}).**", ""]
            continue
        if "<!-- ABLATION -->" in body:
            if ANALYSIS.exists():
                table = ANALYSIS.read_text(encoding="utf-8").replace(
                    "](ablation_",
                    "](../../results/phase3_ppo_mappo/analysis/ablation_")
                body = body.replace("<!-- ABLATION -->", table)
            else:
                missing.append(str(ANALYSIS))
        parts += [shift_headings(body), ""]
    (REPORTS / "final_report.md").write_text("\n".join(parts), encoding="utf-8")
    return missing


if __name__ == "__main__":
    missing = assemble()
    print(f"Wrote {REPORTS / 'final_report.md'}")
    for name in missing:
        print("MISSING:", name)
