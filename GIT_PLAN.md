# خطة الدفعات (commits) — commit لكل عضو باسمه

البريف يمنح درجة على «العمل على Git وسجل الفريق: commit باسم كل عضو ووجود كل الأعضاء في السجل».
هذا الملف يحدد من يدفع ماذا وبأي رسالة. **لم يُنشأ أي commit بعد**، والتسلسل يبدأ من أول دفعة.

## قبل البدء

```bash
git init
git add .gitignore requirements.txt
git -c user.name="<اسم عضو H>" commit -m "chore: project skeleton and requirements"
```

`.gitignore` يمنع `__pycache__` و`.venv` و`.pytest_cache` من الدخول إلى السجل.

## الترتيب

| # | العضو | الملفات | رسالة الدفعة المقترحة |
|---|---|---|---|
| 1 | A | `data/raw_data.csv`، `data/data.csv`، `DATA_CARD.md`، `scripts/generate_data.py`، `smartmon/__init__.py`، `smartmon/models.py`، `smartmon/role_a_data.py`، `tests/test_role_a.py` | `data: add the monitoring series, the data card and error_report` |
| 2 | B | `smartmon/role_b_interpolation.py`، `tests/test_role_b.py` | `interpolation: linear interpolation with extrapolation flagged` |
| 3 | C | `smartmon/role_c_fit.py`، `tests/test_role_c.py` | `fit: least squares line with residuals and SSE` |
| 4 | D | `smartmon/role_d_roots.py`، `tests/test_role_d.py` | `roots: bisection and newton with bracket validation` |
| 5 | E | `smartmon/role_e_differences.py`، `tests/test_role_e.py` | `differences: forward, backward, central and second derivative plus the h study` |
| 6 | F | `smartmon/role_f_integration.py`، `tests/test_role_f.py` | `integration: trapezoid and simpson with odd-interval rejection` |
| 7 | G | `smartmon/role_g_ode.py`، `tests/test_role_g.py` | `ode: euler and rk4 against the exact cooling solution` |
| 8 | H | `main.py`، `conftest.py`، `tests/test_team_cases.py`، `tests/test_pipeline.py`، `tests/test_no_forbidden_libraries.py`، `README.md`، `figures/*.png`، `report/`، `GIT_PLAN.md` | `main: wire the seven loops, add the team cases and the report draft` |

## قواعد عملية

1. **اسم المؤلف في Git يجب أن يكون اسم العضو الحقيقي**، لأن السجل يُقرأ:
   ```bash
   git config user.name "الاسم الكامل"
   git config user.email "البريد الجامعي"
   ```
   إن كان الجهاز مشتركاً، استخدم `git -c user.name="..." commit ...` لكل دفعة.
2. **لا يدفع عضو ملف عضو آخر.** ملف كل دور مكتوب بحيث يمكن دفعه وحده، والاختبار الخاص به يمر وحده:
   `python -m pytest tests/test_role_c.py -q`
3. **الدفعة الثانية لا تُدفع قبل أن تُراجع الأولى**، حتى يبقى السجل مقروءاً بالترتيب نفسه الذي في التقرير.
4. **كل عضو يعدّل تفصيلاً واحداً على الأقل في ملفه** (رسالة خطأ، حالة اختبار إضافية، اسم متغير) قبل الدفع، ليكون الكود كوده، ويكون قادراً على شرح كل سطر.
5. **`figures/` تُدفع مع دفعة H** لأنها مولّدة من `main.py`، ولا تُولّد تلقائياً على جهاز آخر قبل التشغيل.
6. **الملفات المولّدة** (`outputs/results.json`، `outputs/summary.txt`، `outputs/generation_log.txt`) يمكن دفعها أو تجاهلها؛ إن دُفعت فهي دليل على مخرَج التشغيل. لا تُدفع `__pycache__`.

## بعد آخر دفعة

```bash
python scripts/generate_data.py
python main.py
python -m pytest -q
```

النتيجة المتوقعة: 51 قراءة، سبعة أقسام في المخرَج، و114 اختباراً ناجحاً. إن اختلف أي رقم عن التقرير فالتقرير يحتاج تحديثاً، لا الكود.
