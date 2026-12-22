// DrawTo3D setup: one .exe with the whole app attached to its end (see packaging/make_setup.py).
// Installs for the current user only, so no administrator rights are needed.
//   DrawTo3D-Setup.exe [/S] [/D=folder] [/NOSHORTCUTS]      install (/S: no window)
//   Uninstall.exe [/S]                                      remove (a copy of this program without the app)
// C# 5, compiled with the csc.exe that is part of Windows.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("DrawTo3D Setup")]
[assembly: AssemblyProduct("DrawTo3D")]
[assembly: AssemblyVersion(App.Version + ".0")]
[assembly: AssemblyFileVersion(App.Version + ".0")]

static class Installer
{
    public const string Magic = "DT3DPAY1";  // footer: sha256 (32) + length (8) + magic (8)
    const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\DrawTo3D";
    static readonly string[] Own = { "DrawTo3D.exe", "README.txt", "Uninstall.exe" };

    public static string Self { get { return Assembly.GetExecutingAssembly().Location; } }

    public static string DefaultFolder
    {
        get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "DrawTo3D"); }
    }

    static string StartLink { get { return Link(Environment.SpecialFolder.Programs); } }
    static string DesktopLink { get { return Link(Environment.SpecialFolder.DesktopDirectory); } }
    static string Link(Environment.SpecialFolder f) { return Path.Combine(Environment.GetFolderPath(f), "DrawTo3D.lnk"); }

    // ---- the attached app
    public static long PayloadLength(Stream exe, out byte[] hash)
    {
        hash = new byte[32];
        if (exe.Length < 48) return 0;
        exe.Seek(-48, SeekOrigin.End);
        var foot = new byte[48];
        ReadAll(exe, foot);
        if (Encoding.ASCII.GetString(foot, 40, 8) != Magic) return 0;
        Array.Copy(foot, hash, 32);
        return BitConverter.ToInt64(foot, 32);
    }

    static void ReadAll(Stream s, byte[] b)
    {
        for (int n = 0; n < b.Length; )
        {
            int k = s.Read(b, n, b.Length - n);
            if (k == 0) throw new EndOfStreamException();
            n += k;
        }
    }

    static bool IsOurs(string dir) { return File.Exists(Path.Combine(dir, "DrawTo3D.exe")) && Directory.Exists(Path.Combine(dir, "_internal")); }

    public static void Install(string dir, bool desktop, bool shortcuts, Action<int, string> report)
    {
        dir = Path.GetFullPath(dir).TrimEnd('\\');
        bool update = Directory.Exists(dir) && Directory.EnumerateFileSystemEntries(dir).Any();
        if (File.Exists(dir) || (update && !IsOurs(dir)))
            throw new ApplicationException("The folder already contains other files:\n" + dir + "\n\nPlease choose another folder.");
        string fresh = dir + ".new", old = dir + ".old";
        using (var exe = File.OpenRead(Self))
        {
            byte[] hash;
            long len = PayloadLength(exe, out hash);
            if (len <= 0 || len > exe.Length - 48) throw new ApplicationException("This setup file is incomplete. Please download or copy it again.");
            var part = new Part(exe, exe.Length - 48 - len, len);
            report(0, "Checking the setup file...");
            using (var sha = SHA256.Create())
                if (!sha.ComputeHash(part).SequenceEqual(hash))
                    throw new ApplicationException("This setup file is damaged. Please download or copy it again.");
            part.Position = 0;
            if (Directory.Exists(fresh)) Directory.Delete(fresh, true);  // left by an interrupted setup
            try
            {
                using (var zip = new ZipArchive(part, ZipArchiveMode.Read))
                {
                    var files = zip.Entries.Where(e => !e.FullName.EndsWith("/")).ToList();
                    long total = files.Sum(e => e.Length), done = 0;
                    var drive = new DriveInfo(Path.GetPathRoot(dir));
                    if (drive.AvailableFreeSpace < total + (200L << 20))
                        throw new ApplicationException("Not enough free space on " + drive.Name + " (" + ((total >> 20) + 200) + " MB needed).");
                    Directory.CreateDirectory(fresh);
                    string root = fresh + "\\";
                    foreach (var e in files)
                    {
                        string rel = e.FullName.Substring(e.FullName.IndexOf('/') + 1);  // without the top folder
                        string to = Path.GetFullPath(Path.Combine(fresh, rel));
                        if (!to.StartsWith(root, StringComparison.OrdinalIgnoreCase)) throw new ApplicationException("Unexpected path in the setup file.");
                        Directory.CreateDirectory(Path.GetDirectoryName(to));
                        e.ExtractToFile(to, true);
                        done += e.Length;
                        report((int)(98 * done / Math.Max(1, total)), "Copying files...");
                    }
                }
                WriteUninstaller(exe, exe.Length - 48 - len, Path.Combine(fresh, "Uninstall.exe"));
                report(99, "Finishing...");
                if (update)
                {
                    if (Directory.Exists(old)) RemoveApp(old);
                    try { Directory.Move(dir, old); }
                    catch (IOException) { throw new ApplicationException("DrawTo3D is still open. Please close it and try again."); }
                }
                else if (Directory.Exists(dir)) Directory.Delete(dir);
                try { Directory.Move(fresh, dir); }
                catch { if (update) Directory.Move(old, dir); throw; }  // put the previous version back
            }
            catch { try { if (Directory.Exists(fresh)) Directory.Delete(fresh, true); } catch { } throw; }
        }
        if (update) try { RemoveApp(old); } catch { }
        if (shortcuts) Register(dir, desktop);
        report(100, "DrawTo3D is installed.");
    }

    static void WriteUninstaller(Stream exe, long length, string path)
    {
        exe.Position = 0;
        var b = new byte[length];
        ReadAll(exe, b);
        File.WriteAllBytes(path, b);
    }

    static void Register(string dir, bool desktop)
    {
        string app = Path.Combine(dir, "DrawTo3D.exe");
        MakeLink(StartLink, app, dir);
        if (desktop) MakeLink(DesktopLink, app, dir);
        using (var k = Registry.CurrentUser.CreateSubKey(UninstallKey))
        {
            string un = "\"" + Path.Combine(dir, "Uninstall.exe") + "\"";
            k.SetValue("DisplayName", "DrawTo3D");
            k.SetValue("DisplayVersion", App.Version);
            k.SetValue("DisplayIcon", app);
            k.SetValue("InstallLocation", dir);
            k.SetValue("UninstallString", un);
            k.SetValue("QuietUninstallString", un + " /S");
            k.SetValue("EstimatedSize", 1560000, RegistryValueKind.DWord);
            k.SetValue("NoModify", 1, RegistryValueKind.DWord);
            k.SetValue("NoRepair", 1, RegistryValueKind.DWord);
        }
    }

    static void MakeLink(string lnk, string target, string work)
    {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic s = shell.CreateShortcut(lnk);
        s.TargetPath = target;
        s.WorkingDirectory = work;
        s.Description = "2D engineering drawings to 3D CAD models";
        s.Save();
    }

    static string LinkTarget(string lnk)
    {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        return (string)shell.CreateShortcut(lnk).TargetPath;
    }

    // Deletes only what setup put there; anything the user added to the folder stays.
    static void RemoveApp(string dir)
    {
        if (Directory.Exists(Path.Combine(dir, "_internal"))) Directory.Delete(Path.Combine(dir, "_internal"), true);
        foreach (var f in Own) File.Delete(Path.Combine(dir, f));
        if (!Directory.EnumerateFileSystemEntries(dir).Any()) Directory.Delete(dir);
    }

    public static void Uninstall(string dir)
    {
        if (!IsOurs(dir)) throw new ApplicationException("DrawTo3D was not found in\n" + dir);
        string app = Path.Combine(dir, "DrawTo3D.exe");
        try { using (File.Open(app, FileMode.Open, FileAccess.ReadWrite, FileShare.None)) { } }
        catch (IOException) { throw new ApplicationException("DrawTo3D is still open. Please close it and try again."); }
        for (int i = 0; ; i++)  // the Uninstall.exe that started this copy needs a moment to end
        {
            try { RemoveApp(dir); break; }
            catch (Exception ex)
            {
                if (i >= 40 || !(ex is IOException || ex is UnauthorizedAccessException)) throw;
                Thread.Sleep(250);
            }
        }
        foreach (var l in new[] { StartLink, DesktopLink })
            if (File.Exists(l) && string.Equals(LinkTarget(l), app, StringComparison.OrdinalIgnoreCase)) File.Delete(l);
        using (var k = Registry.CurrentUser.OpenSubKey(UninstallKey))
            if (k == null || !string.Equals(k.GetValue("InstallLocation") as string, dir, StringComparison.OrdinalIgnoreCase)) return;
        Registry.CurrentUser.DeleteSubKeyTree(UninstallKey, false);
    }
}

// A window onto part of a file.
class Part : Stream
{
    readonly Stream s; readonly long start, len; long pos;
    public Part(Stream s, long start, long len) { this.s = s; this.start = start; this.len = len; }
    public override bool CanRead { get { return true; } }
    public override bool CanSeek { get { return true; } }
    public override bool CanWrite { get { return false; } }
    public override long Length { get { return len; } }
    public override long Position { get { return pos; } set { pos = value; } }
    public override int Read(byte[] b, int o, int n)
    {
        n = (int)Math.Min(n, len - pos);
        if (n <= 0) return 0;
        s.Position = start + pos;
        n = s.Read(b, o, n);
        pos += n;
        return n;
    }
    public override long Seek(long o, SeekOrigin from) { return pos = from == SeekOrigin.Begin ? o : from == SeekOrigin.Current ? pos + o : len + o; }
    public override void Flush() { }
    public override void SetLength(long v) { throw new NotSupportedException(); }
    public override void Write(byte[] b, int o, int n) { throw new NotSupportedException(); }
}

public class SetupForm : Form
{
    readonly TextBox folder = new TextBox { ReadOnly = true, Left = 20, Top = 88, Width = 380 };
    readonly Button change = new Button { Text = "Change...", Left = 408, Top = 86, Width = 92, Height = 27 };
    readonly CheckBox desktop = new CheckBox { Text = "Put an icon on the desktop", Left = 20, Top = 122, Width = 400, Checked = true };
    readonly ProgressBar bar = new ProgressBar { Left = 20, Top = 160, Width = 480, Height = 18 };
    readonly Label state = new Label { Left = 20, Top = 184, Width = 480, Height = 22 };
    readonly Button go = new Button { Text = "Install", Left = 300, Top = 214, Width = 96, Height = 30 };
    readonly Button close = new Button { Text = "Cancel", Left = 404, Top = 214, Width = 96, Height = 30 };
    bool busy, done;

    public SetupForm()
    {
        SuspendLayout();
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        Text = "DrawTo3D " + App.Version + " Setup";
        Font = new Font("Segoe UI", 9f);
        ClientSize = new Size(520, 260);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        Controls.Add(new Label { Text = "DrawTo3D", Font = new Font("Segoe UI", 15f, FontStyle.Bold), Left = 17, Top = 12, Width = 480, Height = 32 });
        Controls.Add(new Label { Text = "Turns 2D engineering drawings into 3D CAD models (STEP). Needs about 900 MB.", Left = 20, Top = 46, Width = 480, Height = 20 });
        Controls.Add(new Label { Text = "Install in:", Left = 20, Top = 68, Width = 200, Height = 18 });
        Controls.AddRange(new Control[] { folder, change, desktop, bar, state, go, close });
        folder.Text = Installer.DefaultFolder;
        AcceptButton = go;
        change.Click += delegate
        {
            using (var d = new FolderBrowserDialog { Description = "A folder named DrawTo3D is created in the place you choose." })
                if (d.ShowDialog(this) == DialogResult.OK)
                    folder.Text = Path.GetFileName(d.SelectedPath.TrimEnd('\\')).Equals("DrawTo3D", StringComparison.OrdinalIgnoreCase)
                        ? d.SelectedPath : Path.Combine(d.SelectedPath, "DrawTo3D");
        };
        close.Click += delegate { Close(); };
        go.Click += delegate { if (done) Launch(); else Run(); };
        FormClosing += (o, e) => { if (busy) e.Cancel = true; };
        ResumeLayout(false);
    }

    void Launch()
    {
        Process.Start(new ProcessStartInfo(Path.Combine(folder.Text, "DrawTo3D.exe")) { WorkingDirectory = folder.Text, UseShellExecute = true });
        Close();
    }

    void Run()
    {
        busy = true;
        foreach (var c in new Control[] { change, desktop, go, close }) c.Enabled = false;
        string dir = folder.Text;
        bool icon = desktop.Checked;
        int last = -1;
        var work = new Thread(() =>
        {
            string error = null;
            try { Installer.Install(dir, icon, true, (p, t) => { if (p != last) { last = p; BeginInvoke((Action)(() => { bar.Value = p; state.Text = t; })); } }); }
            catch (Exception ex) { error = ex is ApplicationException ? ex.Message : "DrawTo3D could not be installed.\n\n" + ex.Message; }
            BeginInvoke((Action)(() => Finish(error)));
        }) { IsBackground = true };
        work.SetApartmentState(ApartmentState.STA);
        work.Start();
    }

    void Finish(string error)
    {
        busy = false;
        close.Enabled = go.Enabled = true;
        if (error == null)
        {
            done = true;
            go.Text = "Open DrawTo3D";
            go.Left -= 24; go.Width += 24;
            close.Text = "Close";
            return;
        }
        change.Enabled = desktop.Enabled = true;
        bar.Value = 0;
        state.Text = "Not installed.";
        MessageBox.Show(this, error, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }
}

static class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        bool quiet = args.Any(a => a.Equals("/S", StringComparison.OrdinalIgnoreCase));
        Func<string, string> opt = n => args.Where(a => a.StartsWith(n, StringComparison.OrdinalIgnoreCase)).Select(a => a.Substring(n.Length)).FirstOrDefault();
        try
        {
            byte[] hash;
            bool has;
            using (var f = File.OpenRead(Installer.Self)) has = Installer.PayloadLength(f, out hash) > 0;
            string remove = opt("/REMOVE=");
            if (remove != null)  // the temporary copy does the work
            {
                Installer.Uninstall(remove);
                if (!quiet) MessageBox.Show("DrawTo3D was removed.", "DrawTo3D", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return 0;
            }
            if (!has)
            {
                string dir = Path.GetDirectoryName(Installer.Self);
                if (!File.Exists(Path.Combine(dir, "DrawTo3D.exe")))
                    throw new ApplicationException("This setup file is incomplete. Please download or copy it again.");
                if (!quiet && MessageBox.Show("Remove DrawTo3D from this computer?\n\nYour drawings and STEP files are kept.", "DrawTo3D",
                        MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return 1;
                string tmp = Path.Combine(Path.GetTempPath(), "DrawTo3D-remove-" + Guid.NewGuid().ToString("N") + ".exe");
                File.Copy(Installer.Self, tmp);
                Process.Start(new ProcessStartInfo(tmp, (quiet ? "/S " : "") + "\"/REMOVE=" + dir + "\"") { UseShellExecute = false, WorkingDirectory = Path.GetTempPath() });
                return 0;
            }
            if (quiet)
            {
                bool links = opt("/NOSHORTCUTS") == null;
                Installer.Install(opt("/D=") ?? Installer.DefaultFolder, links, links, (p, t) => { });
                return 0;
            }
            Application.Run(new SetupForm());
            return 0;
        }
        catch (Exception ex)
        {
            if (quiet) File.WriteAllText(Path.Combine(Path.GetTempPath(), "DrawTo3D-setup-error.txt"), ex.ToString());
            else MessageBox.Show(ex.Message, "DrawTo3D Setup", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return 2;
        }
    }
}
