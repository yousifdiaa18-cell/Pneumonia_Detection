# مشروع Pneumonia Detection — دليل التشغيل

المشروع جاهز للفتح والتشغيل من Visual Studio Code على Windows. يحتوي على:
- تدريب موديل تصنيف صور أشعة الصدر باستخدام MobileNetV2 وTensorFlow.
- واجهة Streamlit لرفع صورة وتجربة الموديل.
- تقييم على مجموعة الاختبار مع تقرير تصنيف وConfusion Matrix.
- ملفات تشغيل لتسهيل الإعداد على Windows.

> **تنبيه مهم:** هذا مشروع تعليمي فقط، وليس أداة تشخيص طبي. لا تستخدم نتائجه لاتخاذ قرارات صحية.

## 1) المتطلبات
- Windows 10 أو 11.
- Python 3.10 أو 3.11 موصى به.
- VS Code مع إضافة Python.
- اتصال إنترنت عند تثبيت المكتبات وتحميل أوزان MobileNetV2 أول مرة.
- 16GB RAM مناسبة. التدريب يعمل على CPU، وقد يستغرق وقتًا حسب المعالج.

## 2) فتح المشروع
1. فك ضغط `Pneumonia_Detection.zip`.
2. افتح VS Code ثم `File > Open Folder`.
3. اختر مجلد `Pneumonia_Detection` الذي فككت ضغطه.

## 3) إعداد البيئة وتثبيت المكتبات
افتح Terminal داخل VS Code (`Terminal > New Terminal`) وتأكد أن المسار هو مجلد المشروع، ثم نفّذ الأوامر واحدًا تلو الآخر:

```powershell
py -3.11 -m venv .venv
```

إذا لم يكن Python 3.11 مثبتًا وكان لديك Python 3.10، استخدم:
```powershell
py -3.10 -m venv .venv
```

ثم فعّل البيئة:
```powershell
.\.venv\Scripts\Activate.ps1
```

إذا منع PowerShell تشغيل السكربتات، نفّذ هذا الأمر في نفس نافذة Terminal فقط:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```
ثم أعد أمر التفعيل.

بعد ظهور `(.venv)` في بداية السطر، ثبّت المكتبات:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**بديل أسهل:** يمكنك تشغيل `setup_windows.bat` بالنقر المزدوج. إذا كانت البيئة موجودة، لن يعيد إنشاءها.

## 4) تنزيل Dataset
نزّل مجموعة Chest X-Ray Images (Pneumonia) من Kaggle:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

فك الضغط، ثم انسخ مجلد `chest_xray` إلى داخل مجلد المشروع وغيّر اسمه إلى `dataset` بحيث يصبح الشكل:

```text
Pneumonia_Detection/
  dataset/
    train/
      NORMAL/
      PNEUMONIA/
    test/
      NORMAL/
      PNEUMONIA/
    val/
      NORMAL/
      PNEUMONIA/
```

التدريب يستخدم تقسيمًا داخليًا من `train` للتحقق (validation)، ويترك `test` للتقييم النهائي. مجلد `val` الأصلي لا يُستخدم في هذا الإعداد.

## 5) تدريب الموديل
بعد تفعيل البيئة والتأكد من وجود `dataset/train` و`dataset/test`، شغّل:

```powershell
python train.py
```

سيتم حفظ أفضل موديل في:
`model/best_model.keras`

وسيتم حفظ الرسوم والتقرير في مجلد `model/`.

إذا ظهر خطأ ذاكرة، افتح `train.py` وغيّر `BATCH_SIZE = 32` إلى `BATCH_SIZE = 16`.

## 6) تشغيل الواجهة
بعد نجاح التدريب ووجود `model/best_model.keras` شغّل:

```powershell
streamlit run app.py
```

ستظهر وصلة محلية في Terminal، غالبًا:
`http://localhost:8501`

افتحها في المتصفح، ارفع صورة JPG أو PNG، ثم اضغط Analyze Image.

## 7) ملفات المشروع
- `train.py`: تدريب وتقييم النموذج.
- `app.py`: واجهة المستخدم.
- `requirements.txt`: المكتبات.
- `setup_windows.bat`: إعداد البيئة وتثبيت المكتبات.
- `run_dashboard.bat`: تشغيل الواجهة بعد التدريب.
- `model/`: مكان حفظ النموذج والنتائج.

## ملاحظات علمية
- بيانات الصور الطبية قد تحتوي على تحيزات أو تكرار أو اختلافات في الجودة.
- Accuracy وحدها لا تكفي؛ راجع Precision وRecall وF1-score ومصفوفة الالتباس.
- قيمة confidence هي خرج النموذج وليست احتمالًا طبيًا معايرًا.
- لا ترفع صورًا تحتوي على معلومات شخصية أو بيانات مرضى حقيقية.
