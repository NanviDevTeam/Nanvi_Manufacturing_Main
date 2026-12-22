DrawTo3D - 2D engineering drawings to 3D CAD models (STEP)

HOW TO START
With the setup file (DrawTo3D-...-Setup.exe): double-click it and press Install.
   To remove the app later: Windows Settings > Apps > DrawTo3D > Uninstall.
With the zip file: unzip the whole folder (right-click > Extract All), open it and
   double-click DrawTo3D.exe. Keep DrawTo3D.exe together with the _internal folder.
No administrator rights and no Python needed. Windows 10/11, 64-bit.

Windows may say "Windows protected your PC", because the program is not signed.
If you trust the person who gave it to you: More info > Run anyway.

HOW TO USE
1. Open: choose a PDF or DXF drawing, or a scan (PDF, PNG, JPG, TIF, BMP; 300 dpi or more).
2. Convert to STEP (Ctrl+E). A table shows the sizes the tolerances leave open:
   keep the suggested values or enter your own, confirm the unclear ones,
   then choose where to save the file.
3. 3D Model tab: the part with its dimensions. Material: metal, wood, glass or plastic look;
   Save STEP puts its colour into the file. Realistic picture makes a photo-like image
   of the part from the side shown (made by Blender, which is included). Check tab: model compared with the drawing.
A sample drawing is in _internal\samples\sample_flanged_bush.pdf

WHAT IT CAN CONVERT
Turned (round) parts with a dimensioned section view.
Not yet: plates, brackets or housings, and handwritten drawings.
Scans: compare the numbers with the sheet. Numbers that were hard to read must be confirmed.
Always read the Check tab before using a model.

Everything runs on your computer; drawings are not sent anywhere.
Blender is free software under the GPL-3.0: see _internal\blender\README.txt
Source code: https://github.com/DELHIKRISHNAN/DrawTo3D-Windows-CAD-application
