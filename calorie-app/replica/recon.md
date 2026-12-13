# Recon map: تطبيق حساب سعرات وتمارين (مرجع: مران / Miran, iOS id1396961211)

> نبني الوظائف وتجربة الاستخدام فقط. الاسم والشعار والمحتوى (قاعدة الأطعمة، الوصفات، فيديوهات التمارين) ملك للتطبيق الأصلي ولن تُنسخ.

## 1. النطاق

- المنصة: iOS + Android (الأصل على المتجرين، عربي/إنجليزي).
- الشريحة الأساسية (core loop): تسجيل الوجبات اليومية مقابل هدف سعرات محسوب ← متابعة الوزن ← تمارين.
- الجمهور: مستخدم خليجي/سعودي يريد إنقاص الوزن بأكلات محلية.

## 2. المصادر

| المصدر | الحالة | ما أعطاه |
| --- | --- | --- |
| [App Store SA](https://apps.apple.com/sa/app/%D9%85%D8%B1%D8%A7%D9%86-%D8%AD%D8%B3%D8%A7%D8%A8-%D8%A7%D9%84%D8%B3%D8%B9%D8%B1%D8%A7%D8%AA-%D9%88%D8%A7%D9%84%D8%AA%D9%85%D8%A7%D8%B1%D9%8A%D9%86/id1396961211) | محجوب من الشبكة، مقتطفات عبر البحث | الوصف، What's New (Apple Health، تذكيرات) |
| [App Store US](https://apps.apple.com/us/app/%D9%85%D8%B1%D8%A7%D9%86-%D8%AD%D8%B3%D8%A7%D8%A8-%D8%A7%D9%84%D8%B3%D8%B9%D8%B1%D8%A7%D8%AA-%D9%88%D8%A7%D9%84%D8%AA%D9%85%D8%A7%D8%B1%D9%8A%D9%86/id1396961211) | مقتطفات | أسعار IAP قديمة: شهري 5.99$، سنوي 34.99$ |
| [miranapp.com](https://miranapp.com/) | مقتطفات | 120k+ طعام، 900+ وصفة، 500+ تمرين، 40+ مطعم، تقسيم المجاني/Prime |
| [Google Play](https://play.google.com/store/apps/details?id=com.miranapp.trainee) | مقتطفات | مسح الوجبة بالصورة يشمل أكلات سعودية |
| [topaitools](https://topaitools.com/tools/miran) | مقتطفات | AI Trainer، تصحيح الوضعية، عدّ التكرارات |
| [Kimola review report](https://kimola.com/reports/unlock-user-insights-review-report-app-store-sa-157757) | مقتطفات | آراء المستخدمين |
| حساب المستخدم الفعلي | لم يُستخدم | **أهم مصدر ناقص**: الشاشات والحالات الحقيقية |

## 3. Screen inventory (مستنتج، يحتاج تأكيد بلقطات)

| ID | الشاشة | الغرض | مكونات | ثقة |
| --- | --- | --- | --- | --- |
| S01 | Onboarding / الأسئلة | الجنس، العمر، الطول، الوزن، الهدف، النشاط | wizard, picker | مرجّح |
| S02 | تسجيل دخول/حساب | Apple/Google/جوال | auth | مرجّح (شكاوى تسجيل دخول) |
| S03 | الرئيسية / اليوم | حلقة السعرات، macros، الماء، وجبات اليوم | ring, progress bars | مرجّح |
| S04 | يوميات الطعام | فطور/غداء/عشاء/سناك | list, + button | مؤكد |
| S05 | بحث الأطعمة | بحث + نتائج + أطعمة حديثة/مفضلة | search, list | مؤكد |
| S06 | تفاصيل طعام | الكمية، الوحدة، القيم الغذائية | stepper, unit picker | مرجّح |
| S07 | مسح باركود | كاميرا | camera | مؤكد |
| S08 | مسح وجبة بالصورة (Prime) | AI تقدير السعرات | camera, result card | مؤكد |
| S09 | المطاعم | قائمة المطاعم ← المنيو | list | مؤكد |
| S10 | إضافة طعام مخصص | نموذج | form | مرجّح (شكاوى) |
| S11 | الوصفات | تصفح + تفاصيل | grid, detail | مؤكد |
| S12 | خطة الأكل AI (Prime) | خطة يومية | plan view | مؤكد |
| S13 | التمارين / البرامج | مكتبة + برامج (منزلي، حرق دهون، تعافي، قوام) | list, filters | مؤكد |
| S14 | مشغّل التمرين | فيديو، مؤقت، جولات | player, timer | مرجّح |
| S15 | AI Trainer كاميرا | تصحيح وضعية + عدّ تكرارات | camera + pose overlay | مؤكد |
| S16 | التحديات | فردي/أصدقاء/فرق، لوحة متصدرين | leaderboard | مؤكد |
| S17 | المجتمع | منشورات | feed | مؤكد (ورد في المجاني) |
| S18 | الوزن والتقدم | رسم بياني للوزن | chart | مرجّح |
| S19 | التذكيرات | وجبات، ماء، وزن، نشاط | toggles, time picker | مؤكد |
| S20 | الإعدادات/الملف | الأهداف، اللغة، Apple Health | settings | مؤكد |
| S21 | Paywall Prime | شهري/سنوي، بلا تجربة مجانية | plan cards | مؤكد |
| S22 | دعم المدرب (Prime) | تواصل مع مدرب | chat؟ | تخمين للشكل |

## 4. User flows

- **F01 أول تشغيل**: S01 ← S02 ← حساب الهدف ← S03. (عدد خطوات الأصل غير معروف)
- **F02 تسجيل وجبة بالبحث**: S03 ← S04 (+) ← S05 ← S06 ← حفظ. هدف: ≤4 نقرات.
  edge: الطعام غير موجود ← S10؛ بحث بالعامية/إملاء مختلف.
- **F03 باركود**: S04 ← S07 ← S06. edge: باركود غير معروف.
- **F04 صورة وجبة**: S04 ← S08 ← تعديل النتيجة ← حفظ. edge: غير مشترك ← S21.
- **F05 مطعم**: S05/S09 ← المطعم ← الصنف ← S06.
- **F06 تمرين بالكاميرا**: S13 ← S15 ← ملخص (سعرات محروقة تُضاف لليوم).
- **F07 تحدي**: S16 ← انضمام/إنشاء فريق ← تقدم ← لوحة متصدرين.
- **F08 تسجيل الوزن**: إشعار ← S18 ← إدخال ← إعادة حساب الهدف.
- **F09 اشتراك**: أي ميزة Prime ← S21 ← StoreKit/Play Billing.

## 5. Components

Calorie ring, macro bars, meal section card, food row, quantity stepper + unit picker, search bar, camera scanner (barcode / photo / pose), bottom tab bar (اليوم، التمارين، التحديات، المجتمع، الملف — تخمين)، paywall cards، leaderboard row، line chart، reminder toggle row، RTL layout.

## 6. Inferred data model

```
User        id, gender, birth_date, height_cm, goal (lose|maintain|gain), activity_level,
            target_weight, daily_kcal_target, macros_target, locale, is_prime   [مرجّح]
WeightLog   user_id, date, kg                                                     [مرجّح]
Food        id, name_ar, name_en, brand, barcode, restaurant_id?, kcal, protein,
            carbs, fat, servings[] (unit, grams), source (system|user)            [مؤكد: S05,S07,S10]
Restaurant  id, name, logo, items -> Food                                         [مؤكد]
MealEntry   user_id, date, meal (breakfast|lunch|dinner|snack), food_id, qty, unit,
            kcal_snapshot, source (search|barcode|photo|recipe)                   [مؤكد]
WaterLog    user_id, date, ml                                                     [مرجّح]
Recipe      id, title, image, ingredients, steps, kcal/serving                     [مؤكد]
Exercise    id, name, video, muscle_group, met, pose_model?                        [مؤكد]
Program     id, title, level, goal, days[] -> Exercise                             [مؤكد]
WorkoutLog  user_id, date, exercise_id, reps, sets, duration, kcal_burned          [مرجّح]
Challenge   id, type (solo|friends|team), metric, start, end; Team; Participant    [مؤكد]
Post        community feed                                                         [تخمين للحقول]
Reminder    user_id, type (meal|water|weight|activity), time                       [مؤكد]
Subscription user_id, plan (monthly|yearly), store, expires_at                     [مؤكد]
AIPlan      user_id, type (meal|workout), content json                             [مؤكد]
```

## 7. ما لا يمكن نسخه (skip)

- قاعدة الـ120 ألف طعام وبيانات المطاعم: ملكهم. البديل: Open Food Facts (للباركود) + USDA + إدخال يدوي لأكلات سعودية + جمع بيانات المطاعم من مصادرها المنشورة رسميًا.
- الوصفات والفيديوهات: نصنعها أو نرخّصها.
- المجتمع والمستخدمون الحاليون.
- الاسم «مران» وهويته البصرية.

## 8. الحجم

~22 شاشة، 9 flows، ~15 entity. **الحجم: L (ربع سنة)** إن بُني كاملًا. نسخة MVP (F01-F03, F05, F08, S18-S21) = M.

الأجزاء الأصعب:
1. قاعدة أطعمة عربية/سعودية جيدة (هي القيمة الحقيقية للأصل، وليست الكود).
2. مسح الوجبة بالصورة (Vision LLM + تقدير الكمية).
3. AI Trainer بالكاميرا (pose estimation على الجهاز + عدّ تكرارات لكل تمرين).

---

# إضافة: ميزات من MuscleWiki (musclewiki.com)

> الهدف: دمج طريقة تصفح التمارين حسب العضلة داخل قسم التمارين (S13). لا ننسخ الفيديوهات ولا رسومات الجسم.

## الميزات المرصودة

| الميزة | مجاني/Premium عندهم | المصدر |
| --- | --- | --- |
| خريطة جسم تفاعلية (أمام/خلف): تضغط العضلة فتظهر تمارينها | أساسية مجانًا، كاملة في Premium | [gopremium](https://musclewiki.com/gopremium)، [greatist](https://greatist.com/move/this-cool-website-tells-you-exactly-how-to-work-any-muscle) |
| فلتر حسب المعدات المتاحة (dumbbell, barbell, bodyweight, kettlebell, cables, bands, machine…) | بعض الفلاتر Premium | [Google Play](https://play.google.com/store/apps/details/MuscleWiki_App?id=com.musclewiki.macro&hl=en_CA) |
| مكتبة 1,700-2,000 تمرين بفيديو + خطوات مكتوبة | مجاني | [gopremium](https://musclewiki.com/gopremium)، [App Store](https://apps.apple.com/us/app/musclewiki-app/id1096827640) |
| اختيار الجنس (فيديوهات بنموذج رجل/امرأة) | مجاني | [webiano](https://webiano.digital/musclewiki-is-the-gym-shortcut-the-web-was-missing/) [مرجّح] |
| مستوى الصعوبة (Novice / Beginner / Intermediate / Advanced) | مجاني | [workouts](https://musclewiki.com/workouts?page=6) |
| مولّد تمارين (Workout / Routine Generator) حسب الهدف والمستوى | Premium | [beehiiv](https://musclewiki.beehiiv.com/p/unleash-perfect-workout-musclewikis-new-feature) |
| بناء روتين خاص + تتبع الجلسات (sets/reps/weight) | — | [App Store](https://apps.apple.com/us/app/musclewiki-app/id1096827640) |
| حاسبات: سعرات، macros، 1RM | — | [App Store](https://apps.apple.com/us/app/musclewiki-app/id1096827640) |
| قياسات الجسم (Measurements) | — | [App Store](https://apps.apple.com/us/app/musclewiki-app/id1096827640) |
| تجربة مجانية 7 أيام للـPremium | — | [gopremium](https://musclewiki.com/gopremium) |

## شاشات جديدة

| ID | الشاشة | ملاحظات |
| --- | --- | --- |
| S23 | خريطة الجسم (Body Map) أمام/خلف | SVG خاص بنا، كل عضلة path قابل للضغط |
| S24 | قائمة تمارين العضلة | فلاتر: معدات، صعوبة، جنس النموذج |
| S25 | تفاصيل التمرين | فيديو loop، خطوات، العضلات الأساسية/الثانوية مظللة على الخريطة |
| S26 | مولّد التمارين | المدخلات: الهدف، المستوى، المدة، المعدات، العضلات ← روتين |
| S27 | بناء روتين + Workout logger | sets/reps/weight، مؤقت راحة، سجل أوزان سابقة |
| S28 | الحاسبات | 1RM (Epley/Brzycki) — السعرات والـmacros موجودة أصلًا من onboarding |
| S29 | القياسات | خصر، صدر، ذراع، نسبة دهون… مع رسم بياني |

## Flows جديدة

- **F10 تمرين لعضلة**: S13 ← S23 (ضغط العضلة) ← S24 (فلتر معدات) ← S25 ← إضافة لروتين. هدف: 3 نقرات.
- **F11 توليد روتين**: S26 ← معاينة ← حفظ ← S27 (تشغيل وتسجيل) ← السعرات المحروقة تُضاف لليوم (S03).
- **F12 قياسات**: S29 ← إدخال ← رسم بياني بجانب الوزن (S18).

## Data model إضافي

```
Muscle         id, name_ar, name_en, side (front|back), svg_path_id, parent_group
Equipment      id, name_ar, name_en
Exercise  (+)  primary_muscles[], secondary_muscles[], equipment_id, difficulty,
               steps_ar[], steps_en[], video_male, video_female, category (strength|stretch|cardio)
Routine        id, user_id, name, source (manual|generated), days[] -> RoutineExercise(sets, reps, rest)
SetLog         workout_log_id, exercise_id, set_no, reps, weight_kg, rpe?
Measurement    user_id, date, type (waist|chest|arm|thigh|hip|body_fat), value
```

## مصدر محتوى التمارين: القرار الأهم

| الخيار | التكلفة | المخاطرة |
| --- | --- | --- |
| A. MuscleWiki API المرخّص ([الشروط](https://api.musclewiki.com/api-terms)) | اشتراك API | ممنوع تخزين الفيديوهات على سيرفراتنا، إلزامي ذكر "Exercise data and videos provided by MuscleWiki.com"، الترخيص قابل للإلغاء ⇒ قسم التمارين كله رهينة طرف ثالث |
| B. قواعد مفتوحة (wger CC-BY-SA، free-exercise-db) + صور/فيديو نصنعها تدريجيًا | وقت إنتاج المحتوى | جودة أقل في البداية |
| C. خليط: B كأساس + تصوير 100-150 تمرين أساسي بأنفسنا (رجل/امرأة، بلبس محتشم يناسب السوق السعودي) | الأعلى في البداية | الأقل على المدى الطويل، وميزة تنافسية |

التوصية: C. خريطة الجسم SVG نرسمها بأنفسنا (عمل يوم أو يومين)، لا نأخذها من أحد.

---

# إضافة: ميزات من MyFitnessPal (App Store id341232718)

> المصدر: بحث ويب، لأن صفحة المتجر محجوبة في الجلسة. الأسعار الأمريكية: Premium بسعر 19.99$ شهريًا أو 79.99$ سنويًا، وPremium+ بسعر 24.99$ شهريًا أو 99.99$ سنويًا ([المدونة الرسمية](https://blog.myfitnesspal.com/myfitnesspal-membership-pricing-tiers/)، [FitBudd](https://www.fitbudd.com/post/myfitnesspal-app-cost)).

## الفجوات: موجودة عندهم وغير موجودة في خطتنا

| الميزة | عندهم | أولويتنا | ملاحظة |
| --- | --- | --- | --- |
| Quick Add: إدخال سعرات وماكروز مباشرة بلا بحث | مجاني | must | أسرع طريق للتسجيل |
| نسخ وجبة أمس أو يوم كامل، وجبات محفوظة، الأحدث والأكثر استخدامًا | مجاني | must | أكبر موفّر للنقرات |
| منشئ وصفات + استيراد وصفة من رابط | مجاني | should | جدول recipe موجود أصلًا في قاعدتنا |
| تسجيل بالصوت | Premium | should | ميزة لنا: لهجة سعودية («أكلت صحن كبسة ونص») عبر LLM |
| أهداف ماكروز بالغرام أو النسبة، وأهداف لكل وجبة | Premium | should | |
| وضع Net Carbs / كيتو | مجاني | could | |
| تتبع الصيام المتقطع | Premium | should | ميزة لنا: **وضع رمضان** (سحور وإفطار، نافذة الصيام من مواقيت الصلاة، تذكير الماء بعد الإفطار) |
| مخطط وجبات + قائمة مشتريات | Premium+ | could | الربط مع التوصيل عندهم في أمريكا فقط |
| ربط 40+ جهاز وتطبيق | مجاني | Apple Health/Health Connect = must، Garmin/Fitbit = could | |
| تقارير غذائية وأسبوعية + تصدير CSV | Premium | should | |
| أصدقاء ومشاركة اليوميات | مجاني | could | |
| علامة «موثّق» على الطعام | مجاني | must | **نقطة ضعفهم**: قاعدة مفتوحة للمستخدمين مليئة بالأخطاء ([CSPI](https://www.cspinet.org/article/app-how-pick-food-tracking-app)، [دعمهم](https://support.myfitnesspal.com/hc/en-us/articles/360032273292-What-does-the-check-mark-mean)). عندنا الحقلان `confidence` و`is_reviewed` |

## دروس من شكاوى مستخدميهم

1. نقل الباركود خلف الاشتراك سنة 2022 كان أكبر سبب للتقييمات السيئة ([Digital Trends](https://digitaltrends.com/phones/myfitnesspal-barcode-scanning-not-free-premium-subscription)). القرار: **الباركود مجاني**.
2. أي تحديث يزيد عدد النقرات في التسجيل يُعاقَب عليه ([Unstar](https://unstar.app/blog/is-myfitnesspal-premium-worth-it-paywall-app-reviews-2026)). القرار: نقيس عدد النقرات في F02 مع كل إصدار.
3. الإدخالات الخاطئة من المستخدمين تفقد الثقة. القرار: أطعمة المستخدمين تبقى خاصة بصاحبها حتى تُراجع.

---

# إضافة: ميزات من StepsApp (App Store id1037595083)

> المصدر: نصوص صفحة المتجر كما ظهرت في البحث. ما عليه [مرجّح] لم يظهر في المصادر بنص صريح.

| الميزة | عندهم | أولويتنا | ملاحظة |
| --- | --- | --- | --- |
| عدّ الخطوات + المسافة + السعرات المحروقة | مجاني | must | من HealthKit / Health Connect (Core Motion كاحتياط) |
| حلقة هدف الخطوات اليومي في الرئيسية + سجل وتحليل يومي/أسبوعي/شهري | مجاني | must | |
| أهداف مخصصة | Pro | must (مجاني عندنا) | |
| Widget للشاشة الرئيسية وشاشة القفل | Pro | should | يحتاج Swift/WidgetKit حتى لو كان التطبيق Flutter/RN |
| تطبيق Apple Watch + Complication + تمرين GPS من الساعة | جزئيًا Pro | could | watchOS منفصل، تكلفة عالية |
| تحليل شدة التمرين (من نبض الساعة) | Pro | could | |
| لوحات متصدرين يومية/أسبوعية وتحديات مشتركة | مجاني | should | ندمجها مع نظام التحديات (S16) |
| ألوان وثيمات للتطبيق | Pro | could | |
| أيام متتالية (streaks) ورسائل تحفيزية [مرجّح] | — | should | |

## تكامل مع باقي التطبيق (ما لا يفعله StepsApp)

- الخطوات الزائدة عن خط الأساس تضيف سعرات لرصيد اليوم (مع خيار لإيقافها، لأن البعض يفضّل ألا يأكل مقابل الحرق).
- تحدي «مشي بعد العشاء» و«10 آلاف خطوة في رمضان»، ويرتبط بوضع رمضان.
- أسعارهم: PRO بسعر 4.99$ شهريًا أو 19.99$ سنويًا. الأسعار تختلف بين المصادر والدول.

---

# إضافة: ميزات من FITINDEX (App Store id1327763738)

> تطبيق مرافق لميزان ذكي (BIA بأربعة أقطاب، وموديل بثمانية). القيم تأتي من الجهاز لا من التطبيق.

| الميزة | عندهم | أولويتنا | كيف نبنيها بلا ميزان خاص بنا |
| --- | --- | --- | --- |
| 13 مقياسًا: الوزن، BMI، الدهون، الماء، العضلات الهيكلية، الدهون الحشوية، العظام، BMR، عمر الجسم… | من الميزان | should | **قراءتها من Apple Health / Health Connect** لأي ميزان يرسل لهما (FITINDEX، Withings، Xiaomi، Eufy…) |
| ربط مباشر بالميزان عبر Bluetooth | أساسي | skip | البروتوكول خاص بالشركة ولا SDK عامًا [مرجّح]. نعتمد على Health |
| إدخال يدوي للقياسات | — | must | موجود في S29 |
| تقدير نسبة الدهون بلا ميزان | — | should | معادلة US Navy (طول، رقبة، خصر، ورك) مع وسم «تقديري» |
| رسوم اتجاه + أهداف (وزن ودهون) | نعم | must | مع S18 |
| عدة مستخدمين على جهاز واحد (العائلة) | نعم | could | ملفات عائلية بحساب واحد |
| تصدير CSV | نعم | should | مشترك مع تقارير MFP |
| مزامنة HealthKit (الوزن، الدهون، BMI، الكتلة الخالية من الدهون) | نعم | must | قراءة وكتابة |

## ما نتميز به
- إذا عرفنا نسبة الدهون، نحسب هدف السعرات بمعادلة Katch-McArdle (على الكتلة الخالية من الدهون) بدل Mifflin. هذا أدق للرياضيين.
- ننبه إن نزل الوزن وكانت الخسارة من العضلات (نزول الكتلة الخالية أسرع من الدهون)، ونقترح رفع البروتين وتمارين القوة.
- قراءات BIA تتأثر بالماء والأكل والوقت، لذلك ننصح بالقياس صباحًا بعد الحمام وقبل الأكل، ونعرض متوسطًا متحركًا لسبعة أيام بدل القراءة اليومية.

---

# إضافة: ميزات من Withings (App Store id542701020)

> تطبيق مرافق لأجهزة Withings: موازين، ساعات، جهاز ضغط، جهاز تحليل نوم. اشتراك Withings+ بسعر 9.99$ شهريًا أو 99.99$ سنويًا، ومراجعة ECG بطبيب قلب بسعر 59.99$ ([Withings+](https://www.withings.com/us/en/pages/withings-plus)، [الدعم](https://support.withings.com/hc/en-us/articles/14166469200529)).

| الميزة | عندهم | أولويتنا | ملاحظة |
| --- | --- | --- | --- |
| Health Improvement Score: مؤشر صحي واحد يجمع كل البيانات | مجاني | should | عندنا: «مؤشر اليوم» من الأكل والخطوات والنوم والماء والتمرين |
| رسوم اتجاه لكل المقاييس (وزن، تركيب جسم، نوم، نبض، ضغط) | مجاني | should | نوم ونبض راحة وضغط **للعرض فقط** من Apple Health / Health Connect |
| ملخص صحي سنوي + تقارير دورية | Withings+ | should | ملخص شهري، و«ملخص رمضان» قابل للمشاركة |
| مساعد صحي ذكي 24/7 + ربط مع منصات AI | Withings+ | should | «اسأل مدربك» عن بياناتك (LLM)، مع حدود واضحة: لا تشخيص |
| برامج موجهة (وزن، نوم، تغذية، نشاط) بمحتوى يومي | Withings+ | could | برامج 4 إلى 8 أسابيع مبنية على قاعدة التمارين والوصفات |
| Longevity Scores | Withings+ | skip | ادعاءات صحية تحتاج دليلًا علميًا |
| مراجعة ECG بطبيب قلب، وتتبع ضغط الدم سريريًا | مدفوع | skip | جهاز طبي، يحتاج ترخيص SFDA. خارج النطاق |
| تعدد الأجهزة وإقرانها | أساسي | skip | نعتمد على Health بدل الأجهزة مباشرة |

## القاعدة التي نخرج بها من FITINDEX وWithings
لا نبني تكاملات أجهزة. **Apple Health وHealth Connect هما طبقة الأجهزة**: نقرأ منهما الوزن وتركيب الجسم والخطوات والنوم والنبض، ونكتب إليهما السعرات والماء والتمارين.
وأي ميزة تقيس أو تفسّر مؤشرًا طبيًا (ضغط، ECG، سكر) نعرضها كبيانات فقط، بلا تفسير ولا تنبيه طبي.

---

# إضافة: ميزات من Seven: 7 Minute Workout (App Store id650276551)

> تمارين HIIT قصيرة بوزن الجسم. تقييمها 4.8 من حوالي 137 ألف تقييم ([IndieTower](https://indietower.com/apps/ios/650276551)). الاشتراك اسمه 7 Club.

| الميزة | عندهم | أولويتنا | ملاحظة |
| --- | --- | --- | --- |
| تمارين جاهزة قصيرة (7 دقائق) بلا أدوات | مجاني جزئيًا | must | **ينقص قاعدتنا:** جدول `workout` + `workout_item` (تمرين، مدة، راحة، ترتيب) |
| مشغّل التمرين: عدّ تنازلي، التمرين التالي، صوت مدرب | مجاني | must | صوت مدرب **بالعربي** (تسجيل أو TTS) |
| خطة شخصية حسب الهدف والمستوى | 7 Club | should | تتقاطع مع مولّد الروتين (MuscleWiki) |
| 200+ تمرين وكل الخطط | 7 Club | — | عندنا 955 في القاعدة |
| قلوب (Hearts): تخسر قلبًا إن فوّت يومًا، وتشتري قلبًا إضافيًا [مرجّح] | مجاني + شراء | should | streak يسامح على يوم فائت بدل أن يكسر السلسلة. نقدمه مجانًا |
| تمارين جماعية وتحديات مع الأصدقاء | مجاني | could | مع S16 |
| برنامج ولاء ومكافآت | 7 Club | could | شارات وإنجازات |
| Apple Watch | مجاني | could | مستخدمون يشتكون من عدم المزامنة |
| مدرب معتمد | 7 Club | skip | خدمة بشرية |

## ما نتميز به
- «تمرين قبل الفطور» و«7 دقائق في المكتب» بلا قفز (مناسب للعباءة والثوب والجيران).
- السعرات المحروقة من التمرين تضاف لرصيد اليوم مباشرة.

---

# إضافة: ميزات من Water Reminder - Daily Tracker (VGFIT, App Store id1221965482)

> تقييمه 4.7 من حوالي 79 ألف تقييم ([IndieTower](https://indietower.com/apps/ios/1221965482)). مجاني مع اشتراك. الساعة والـWidgets وإزالة الإعلانات في المدفوع.

| الميزة | عندهم | أولويتنا | ملاحظة |
| --- | --- | --- | --- |
| حساب هدف الماء اليومي (وزن ونشاط) | مجاني | must | نضيف عليه: **حرارة الجو** بموقع المستخدم والخطوات والتمرين |
| تذكيرات بين الاستيقاظ والنوم بفاصل يختاره المستخدم | مجاني | must | تتوقف تلقائيًا عند بلوغ الهدف |
| أنواع مشروبات، تسجل الماء والكافيين والسعرات والسكر | مجاني | should | **قاعدتنا تغطيها:** فيها `water_g` و`caffeine_mg` لكل مشروب |
| كتابة الماء في Apple Health (قسم التغذية) | مجاني | must | |
| Widget إضافة سريعة + تقدم اليوم | مدفوع | should | |
| Apple Watch | مدفوع | could | |
| رسوم وتاريخ | مجاني | must | |

## ما نتميز به
- **ماء رمضان:** الهدف يتوزع على الفترة من الإفطار إلى السحور، والتذكيرات تتوقف في النهار وتعمل بعد المغرب.
- **حرارة السعودية:** يرتفع الهدف تلقائيًا في أيام الحر (+500 مل فوق 40°م، قيمة تقديرية تحتاج مراجعة طبية) ومع تمارين الخارج.
- كوب الشاي والقهوة يُحسب سوائل، لكن يظهر معه الكافيين اليومي مع تنبيه عند تجاوز 400 ملغ (حد EFSA للبالغين).

---

# إضافة: ميزات من StressWatch: AI Stress Monitor (App Store id6444737095)

> يعمل مع Apple Watch، ويقرأ HRV ونبض الراحة من Apple Health. تقييمه حوالي 4.7 من حوالي 24 ألف تقييم. Pro بسعر 29.99$ سنويًا ([IndieTower](https://indietower.com/apps/ios/6444737095)، [AppAdvice](https://appadvice.com/app/stresswatch-ai-stress-monitor/6444737095)).

| الميزة | عندهم | أولويتنا | ملاحظة |
| --- | --- | --- | --- |
| مؤشر توتر من HRV ونبض الراحة (عبر Apple Health) | مجاني جزئيًا | could | يحتاج ساعة. **مؤشر عافية لا قياس طبي** |
| تنبيه عند ارتفاع التوتر | Pro؟ | should | التنبيه يقترح **تمرين تنفس من قاعدتنا** (التنفس المربع، 4-7-8) بدل رقم فقط |
| سجل المزاج والمشاعر | مجاني | should | سؤال سريع بخمسة وجوه |
| سجل ماء وكافيين وضوء شمس ونوم | جزئيًا | — | ماء وكافيين ونوم موجودة عندنا |
| Complication على وجه الساعة | Pro | could | ضمن تطبيق الساعة لاحقًا |

## مخاطر
- مستخدمون يشتكون أن HRV عندهم يختلف كثيرًا عن قراءة ECG، والمطوّر يرد بأن المعتبر هو الاتجاه العام لا القراءة الواحدة ([JustUseApp](https://justuseapp.com/en/app/6444737095/stresswatch-ai-stress-monitor/reviews)). القرار: نعرض اتجاه 7 أيام، ولا نعطي رقم «توتر» لحظيًا.
- لا نستخدم كلمات تشخيصية مثل «قلق» أو «اكتئاب». نستخدم «طاقة» و«استشفاء» و«ضغط يومك».

## ما نتميز به: الربط مع الأكل
- **الأكل العاطفي:** نربط المزاج والتوتر وقلة النوم بالأكل المسجّل. مثال: «في الأيام التي نمت فيها أقل من 6 ساعات، أكلت 420 سعرة زيادة وأغلبها سكريات».
- اقتراح «الأكل الواعي» (من قاعدة التأمل) قبل الوجبة في الأيام المتوترة.
