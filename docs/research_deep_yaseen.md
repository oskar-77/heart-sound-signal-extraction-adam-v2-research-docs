# تحقق Yaseen في Chen & Gu (2025) وHua et al. (2026)

## نطاق التحقق

استخدمت النصين الأصليين المنشورين وDOI كمصدرين أساسيين، وملف Excel المرفق كمرجع مساعد فقط. فُصلت نتائج Yaseen عن نتائج PhysioNet، ولم تُنسب النتائج aggregate متعددة المصادر إلى Yaseen.

## Chen & Gu (2025): HSDFE-Net

**المصدر الأساسي:** Hao Chen and Wenye Gu, “A dual branch feature extraction network for heart sound signal analysis,” *Scientific Reports*, 15, 27557 (2025). DOI: [10.1038/s41598-025-12303-0](https://doi.org/10.1038/s41598-025-12303-0). النص الكامل: [PMC12307704](https://pmc.ncbi.nlm.nih.gov/articles/PMC12307704/).

- **هل استُخدم Yaseen مباشرة؟** نعم. استخدم البحث مجموعة Yaseen-PCG المنشورة من Yaseen et al. بوصفها مجموعة مستقلة في جدول البيانات والتجارب، وليس مجرد ذكر مرجعي.
- **المهمة وعدد الفئات:** تصنيف خماسي لفئات Yaseen: AS (aortic stenosis)، MR (mitral regurgitation)، MS (mitral stenosis)، MVP (mitral valve prolapse)، وN (normal).
- **عدد التسجيلات:** 1,000 تسجيل، 200 لكل فئة. هذا عدد التسجيلات، وليس عدد المرضى.
- **patient-level availability:** غير منشور في النص المتحقق. لا يذكر البحث عدد المرضى، أو معرفات المرضى، أو ضمان عدم وجود تسجيلات للشخص نفسه بين أجزاء التقسيم. لذلك لا يمكن اعتبار التحقق patient-independent.
- **المعالجة المسبقة الخاصة بـYaseen:** يذكر البحث أن تسجيلات Yaseen المنقاة أُعيد أخذ عيناتها إلى 8,000 Hz، وحُولت إلى mono، ووُحدت إلى ثلاثة cardiac cycles. وفي مسار النموذج طُبق band-pass بين 25 و400 Hz، ثم downsampling إلى 1,000 Hz، وتطبيع إلى أقصى قيمة مطلقة يساوي 1. يذكر النص استبعاد التسجيلات ذات الضوضاء/الآثار الشديدة، لكنه لا يحدد كامل معايير الاستبعاد أو تفاصيل المرشح الرقمية.
- **الميزات:** مساران. الأول conventional audio features: zero-crossing rate، spectral centroid، spectral bandwidth، spectral rolloff، MFCC، وchroma. والثاني bi-spectrum بوصفه higher-order spectral feature مبنيًا على third-order cumulant. جرى تطبيع bi-spectrum إلى 0–255 وإعادة تشكيله لمدخل CNN. تذكر الخوارزمية حساب mean وstandard deviation للميزات التقليدية ودمجهما في feature vector.
- **البنية:** HSDFE-Net dual branch. فرع 1DCNN للميزات الصوتية التقليدية مع attention/SENet، وفرع 2DCNN لميزات bi-spectrum. تتضمن كتل 2D قنوات 32 ثم 16 ثم 8 بحسب الوصف المنشور، ثم تُدمج مخرجات الفرعين concatenation، ويُطبق Dropout، ثم fully connected classifier.
- **التحقق:** يذكر قسم التجارب تقسيم البيانات إلى training/validation/test بنسبة 8:1:1. لا يقدم النص المتحقق بروتوكولًا منفصلًا خاصًا بـYaseen يثبت patient-level split، ولا يذكر cross-validation لـYaseen. لذلك المقارنة مع v6.3 يجب أن تسجلها كـrandom/sample-level أو غير محددة، لا كتحقق على مستوى المريض.
- **نتائج Yaseen المفصولة:** من جدول 3: Accuracy = **99.00%**، وmacro-F1 (mF1) = **99.00%**. النتائج الصفية المنشورة: AS precision/recall/F1 = 100/100/100%؛ MR = 100/95/97.44%؛ MS = 100/100/100%؛ MVP = 95.24/100/97.56%؛ N = 100/100/100%. هذه الأرقام تخص Yaseen فقط. لا ينشر البحث Balanced Accuracy أو AUROC لـYaseen.
- **زمن التدريب وRAM/CPU:** لا ينشر زمن التدريب ولا RAM ولا مواصفات CPU في النص المتحقق. ينشر فقط Windows 10، Python، NVIDIA RTX 3060 بذاكرة فيديو 12 GB، CUDA 11.7، Adam، learning rate 0.001، 200 epochs، batch size 16. لا تُحوّل ذاكرة GPU إلى RAM.
- **الأدوات:** Python، Windows 10، CUDA 11.7، NVIDIA RTX 3060، Adam. لا يذكر النص المتحقق إصدارات مكتبات Python أو مستودع كود للنموذج.
- **إمكانية إعادة التنفيذ:** **جزئية**. مجموعة Yaseen متاحة عبر GitHub المشار إليه في قسم Data availability، وتتوفر الفكرة المعمارية وبعض hyperparameters. لكن patient split/seed، تفاصيل كاملة لمعاملات الميزات والمرشح، وإتاحة كود التنفيذ ليست موثقة بما يكفي لإعادة إنتاج رقم 99.00% حرفيًا.

## Hua et al. (2026): HSD-Net

**المصدر الأساسي:** C. Hua, Y. Tian, L. Li and X. Zhou, “HSD-Net: a dual-branch CNN-BiLSTM network with hybrid cepstral fusion for heart sound classification,” *Frontiers in Medical Technology*, 8:1883548 (2026). DOI: [10.3389/fmedt.2026.1883548](https://doi.org/10.3389/fmedt.2026.1883548). النص الكامل: [PMC13529997](https://pmc.ncbi.nlm.nih.gov/articles/PMC13529997/).

- **هل استُخدم Yaseen مباشرة؟** نعم. استُخدم Yaseen كـsecondary/additional public dataset في تجربة خماسية الفئات، مع جداول منفصلة للأداء وablation.
- **المهمة وعدد الفئات:** تصنيف خماسي: N، AS، MS، MR، MVP.
- **عدد التسجيلات:** 1,000 تسجيل، 200 لكل فئة. يصف النص التسجيلات بأنها جُمعت من قواعد عامة ودراسات سريرية متعددة، لكن لا يعطي عدد المرضى.
- **patient-level availability:** غير متاح في النص المنشور. لا توجد أعداد مرضى أو patient IDs أو تصريح بأن طيات 10-fold خالية من مشاركة المريض. وبالعكس، البروتوكول الموصوف يقسم “all samples” عشوائيًا وبشكل stratified إلى 10 folds، وهو sample-level description لا patient-level validation.
- **المعالجة المسبقة الخاصة بـYaseen:** التسجيلات mono، 8,000 Hz، مدة فعالة 2 s، ثم أُعيد أخذ عيناتها إلى 2,000 Hz. طُبق fifth-order Butterworth band-pass من 20 إلى600 Hz في الإعداد النهائي، مع تجارب 20–200 و20–400 و20–700 و20–800 Hz. احتفظت Yaseen بمدتها الأصلية 2 s؛ التسجيلات/المقاطع الأقصر من الطول المطلوب استُبعدت. في استخراج MFCC: pre-emphasis، framing بطول 100 عينة (50 ms عند 2,000 Hz)، hop/shift = 40 عينة (20 ms)، Hamming window، FFT، 40 Mel filters، و13 cepstral coefficients. استُخدم IMFCC للتركيز على المكونات عالية التردد، مع first-order delta coefficients ضمن hybrid fusion.
- **الميزات:** أربع إعدادات جرى اختبارها: MFCC، MFCC + delta-MFCC، MFCC + IMFCC، والإعداد المقترح MFCC + IMFCC + first-order deltas. المدخل النهائي سلسلة feature sequence بعدد 52 ميزة لكل frame وفق جدول البنية.
- **البنية:** HSD-Net dual-branch CNN-BiLSTM. فرع CNN بثلاث كتل Conv(32)+SE+Pool، ثم Conv(64)+SE+Pool، ثم Conv(128)+Dropout وglobal average pooling إلى embedding بحجم 128. فرع BiLSTM بطبقتين: 32 units/direction ثم 64 units/direction، ثم temporal average pooling إلى 128. يُسقط كل embedding إلى 32، تُدمج المتجهات إلى 64، ثم FC(64→64)+Dropout+SE، وFC(64→32)+Dropout، ثم two-unit Softmax.
- **التحقق:** 10-fold stratified cross-validation على مستوى التسجيلات/العينات. في كل fold: 9 folds للتدريب وfold للاختبار. أُخذ 10% عشوائيًا من training split للتحقق الداخلي. استُخدم early stopping على validation loss ب patience=10 وReduceLROnPlateau factor=0.5 بعد 10 epochs، مع class weights محسوبة من inner training subset فقط. لا يثبت النص patient-level separation.
- **نتائج Yaseen المفصولة:** جدول 11، متوسط 10 folds: Accuracy macro-average = **99.32% ± 0.20%**، Sensitivity = 98.30% ± 0.45%، Specificity = 99.57% ± 0.16%، Precision = 98.34% ± 0.32%، Macro-F1 = **98.30% ± 0.30%**. القيم الصفية للـF1: AS 98.51% ± 0.28؛ MR 97.50% ± 0.33؛ MS 99.03% ± 0.29؛ MVP 97.46% ± 0.31؛ Normal 99.01% ± 0.29.
- **AUROC لـYaseen:** نعم، منفصل عن PhysioNet. ROC one-vs-rest، وAUC macro-averaged across the five classes. HSD-Net AUC = **1.000**؛ للمقارنة داخل Yaseen فقط CNN-only = 0.996 وBiLSTM-only = 0.996.
- **Balanced Accuracy لـYaseen:** غير منشورة كمقياس مستقل. لا تُستبدل بها Accuracy أو متوسط Sensitivity/Specificity.
- **زمن التدريب وRAM/CPU:** لا ينشر البحث زمن التدريب أو RAM. ينشر CPU Intel Core i5-14600KF (3.50 GHz)، GPU NVIDIA RTX 4070، Windows 11 Pro، Python 3.9.21، TensorFlow 2.10.0، CUDA 11.8، Librosa 0.11.0، SciPy 1.13.1، batch size 32، حد أقصى 100 epochs، Adam وinitial learning rate 0.001. ينشر أيضًا **inference latency** لـHSD-Net = 43 ms، لكنه ليس زمن تدريبًا ولا نتيجة Yaseen-specific؛ لا ينبغي عرضه كزمن تدريب أو كأداء Yaseen.
- **الأدوات:** Python، Librosa، SciPy، TensorFlow، CUDA، Adam، وSE modules داخل النموذج. البيانات متاحة عبر GitHub Yaseen وPhysioNet.
- **إمكانية إعادة التنفيذ:** **جزئية إلى جيدة على مستوى الوصف**: البيانات العامة، feature pipeline، طبقات البنية، fold protocol، وhyperparameters الأساسية موصوفة. لكنها ليست إعادة تنفيذ حرفية مضمونة لأن كود النموذج/الـpipeline الكامل، seed، patient IDs، وطريقة ضمان عدم تداخل المرضى غير منشورة في النص المتحقق.

## ما يمكن مقارنته فعلاً مع v6.3

يمكن مقارنة v6.3 مباشرة مع **مهمة Yaseen الخماسية** في البحثين، وعدد التسجيلات (1,000؛ 200 لكل فئة)، أسماء الفئات، نوع المعالجة المعلنة، نوع الميزات، البنية، وبروتوكول التحقق. المقاييس الرقمية القابلة للمقارنة هي: Chen Accuracy 99.00% وmacro-F1 99.00%؛ Hua Accuracy 99.32% ± 0.20% وmacro-F1 98.30% ± 0.30% وmacro one-vs-rest AUROC 1.000.

لا يصح دمج أو متوسط أرقام Yaseen مع PhysioNet. ولا يصح مقارنة Balanced Accuracy لأن البحثين لا يقدمانها كمقياس Yaseen مستقل. كما أن نتائج Chen ليست cross-validation منشورة مثل Hua، ونتائج Hua مبنية على 10-fold sample-level CV مع غياب إثبات patient-level separation.

## Gaps

- عدد المرضى/التسجيلات لكل مريض في Yaseen غير منشور في البحثين؛ المتاح هو عدد التسجيلات فقط.
- patient-level availability وضمان عدم تسرب تسجيلات المريض بين train/validation/test أو بين طيات Hua غير موثق.
- Chen لا ينشر AUROC أو Balanced Accuracy لـYaseen، ولا زمن التدريب أو RAM/CPU.
- Hua لا ينشر Balanced Accuracy أو زمن التدريب أو RAM؛ 43 ms هو inference latency فقط.
- كود التنفيذ الكامل، random seeds، وقواعد التقسيم الدقيقة غير موثقة بما يكفي لإعادة إنتاج النتائج رقميًا بصورة مطابقة.
- لا يمكن تحويل متوسط Sensitivity/Specificity في Hua إلى Balanced Accuracy دون تصريح منهجي صريح؛ لذلك لم أدرج قيمة مشتقة ضمن findings.
- أي نتائج عامة تخص PhysioNet، بما فيها AUC=0.99 في Hua أو Accuracy/mF1 الخاصة بـPhysioNet في Chen، مستبعدة من نتائج Yaseen هنا.

## المصادر

1. Chen H, Gu W. [Scientific Reports DOI 10.1038/s41598-025-12303-0](https://doi.org/10.1038/s41598-025-12303-0).
2. Chen H, Gu W. [Full text, PMC12307704](https://pmc.ncbi.nlm.nih.gov/articles/PMC12307704/).
3. Hua C, Tian Y, Li L, Zhou X. [Frontiers DOI 10.3389/fmedt.2026.1883548](https://doi.org/10.3389/fmedt.2026.1883548).
4. Hua C, Tian Y, Li L, Zhou X. [Full text, PMC13529997](https://pmc.ncbi.nlm.nih.gov/articles/PMC13529997/).
5. Yaseen GY, Son, Kwon S. [Classification of heart sound signal using multiple features, DOI 10.3390/app8122344](https://doi.org/10.3390/app8122344).
6. الملف المساعد: `/home/ubuntu/upload/قالبالمراجعالمعتمد٢٧بحث.xlsx`.
