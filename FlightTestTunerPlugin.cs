using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
using MissionPlanner;
using MissionPlanner.Plugin;

namespace FlightTestTunerPlugin
{
    public class FlightTestTunerPlugin : Plugin
    {
        public override string Name { get { return "Flight-Test Log Tuner Launcher"; } }
        public override string Version { get { return "1.0"; } }
        public override string Author { get { return "Custom"; } }

        private const string TunerDir = @"C:\Users\KARSHAK_Tamal\.gemini\antigravity\scratch\tecs-log-tuner";

        public override bool Init()
        {
            return true;
        }

        public override bool Loaded()
        {
            Host.MainForm.BeginInvoke((MethodInvoker)(() =>
            {
                try
                {
                    var menuItem = new ToolStripMenuItem("Open Flight-Test Log Tuner");
                    menuItem.Click += (s, e) => LaunchTuner();
                    Host.FDMenuMap.Items.Add(menuItem);
                }
                catch (Exception ex)
                {
                    CustomMessageBox.Show("FlightTestTunerPlugin Error: " + ex.Message);
                }
            }));
            return true;
        }

        private void LaunchTuner()
        {
            string py = Path.Combine(TunerDir, @".venv\Scripts\pythonw.exe");
            string script = Path.Combine(TunerDir, "app.py");

            if (!File.Exists(py) || !File.Exists(script))
            {
                CustomMessageBox.Show("Could not find Flight-Test Log Tuner at:\n" + TunerDir);
                return;
            }

            try
            {
                var psi = new ProcessStartInfo();
                psi.FileName = py;
                psi.Arguments = "\"" + script + "\"";
                psi.WorkingDirectory = TunerDir;
                psi.UseShellExecute = false;
                Process.Start(psi);
            }
            catch (Exception ex)
            {
                CustomMessageBox.Show("Failed to launch Log Tuner: " + ex.Message);
            }
        }

        public override bool Exit()
        {
            return true;
        }
    }
}

