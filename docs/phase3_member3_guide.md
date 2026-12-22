# دليل Member 3 — Phase 3 (PPO & MAPPO)

فكّي ملفات `m3_phase3.zip` فوق فولدر المشروع (نفس المسارات).

## المطلوب ← الملف
| المطلوب في البلان | الملف |
|---|---|
| MAPPO: centralized critic + decentralized actors | `src/algorithms/mappo.py` |
| Single-Agent vs Two-Agent ablation | `src/algorithms/ablation_teams.py`, `scripts/analyze_phase3_m3.py` |
| Tune PPO و MAPPO | `scripts/tune_phase3.py` |
| كل الداتا بـ 3 seeds + حفظ الموديلات | `scripts/train_phase3.py` |
| Augmentation GUI Table | `src/gui/` |
| Unit tests | `tests/test_mappo.py` |
| Validate PPO/MAPPO | `scripts/validate_m3.py` |
| Final report + submission | `docs/reports/phase3_ppo_mappo.md`, `scripts/assemble_report.py`, `scripts/make_submission.py` |

## الخطوات بالترتيب
**0) التجهيز**

    pip install -r requirements.txt
    python -m pytest tests/test_mappo.py tests/test_ppo.py

**1) Smoke test** (دقايق، وفي فولدر لوحده)

    python -m scripts.train_phase3 --light --episodes 4 --datasets wdbc --seeds 42 --out results/smoke

**2) قبل الـ runs النهائية اتفقي مع التيم**
- Member 4: لو ضاف Latent-Space الـ action space هيتغير. الكود بيقرا الحجم من الـ environment، بس لازم التدريب النهائي يبقى **بعد** الدمج.
- Member 5: أوزان الـ reward النهائية.
- Members 1, 2, 4: حد الصفوف `--max-train-rows 10000` (Credit Card كبير جداً). لازم كل الخوارزميات والـ baselines تستخدم نفس الحد.
- معنى "single agent": هنا agent واحد PPO على الـ joint action، ومعاه `fs_only` و `aug_only`.

**3) Tuning** (على validation بس)

    python -m scripts.tune_phase3 --episodes 100 --trials 6

**4) التدريب النهائي** (72 run، طويل جداً. لو وقف شغّلي نفس الأمر وهيكمل)

    python -m scripts.train_phase3 --episodes 300 --config results/phase3_tuning/best_params.json

**5) التحليل والتأكد**

    python -m scripts.analyze_phase3_m3
    python -m scripts.validate_m3

**6) الـ GUI** → افتحي http://127.0.0.1:8000/augmentation

    python -m src.gui.augmentation_table

للدمج: Member 1 يضيف `app.include_router(create_router(LOG_DIR))`، و Member 4 ينادي `mountAugmentationTable(div)` جوه الـ GUI Shell.

**7) التقرير والتسليم**
- اكتبي جزء Discussion مكان الـ TODO بعد ما النتايج تطلع.
- عدّلي أسماء ملفات باقي الأعضاء في `SECTIONS` لو مختلفة.

    python -m scripts.assemble_report
    python -m scripts.make_submission
