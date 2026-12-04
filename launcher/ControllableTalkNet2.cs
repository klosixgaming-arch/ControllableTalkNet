using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Text.RegularExpressions;

namespace ControllableTalkNetLauncher
{
    internal static class Program
    {
        private static int Main(string[] args)
        {
            Console.Title = "ControllableTalkNet 2.0 Studio";
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            Directory.SetCurrentDirectory(baseDir);

            // Check optional --check-only mode for automated verification
            bool checkOnly = false;
            foreach (string a in args)
            {
                if (string.Equals(a, "--check-only", StringComparison.OrdinalIgnoreCase))
                {
                    checkOnly = true;
                }
            }

            string host = "127.0.0.1";
            int port = 8050;
            ReadHostPort(Path.Combine(baseDir, "config.local.json"), ref host, ref port);
            string connectHost = (host == "0.0.0.0" || host == "::" || string.IsNullOrWhiteSpace(host)) ? "127.0.0.1" : host;
            string url = string.Format("http://{0}:{1}", connectHost, port);

            if (checkOnly)
            {
                Console.WriteLine("ControllableTalkNet 2.0 Launcher OK | Root: " + baseDir + " | URL: " + url);
                return 0;
            }

            // If Web Studio is already running on this port, open the browser directly without spawning a duplicate server
            if (IsPortOpen(connectHost, port, 350))
            {
                Console.WriteLine("ControllableTalkNet 2.0 is already running at " + url);
                Console.WriteLine("Opening browser...");
                try
                {
                    Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
                }
                catch (Exception ex)
                {
                    Console.WriteLine("Could not open browser automatically: " + ex.Message);
                    Console.WriteLine("Open manually: " + url);
                    PauseBeforeExit();
                }
                return 0;
            }

            string venvPy = Path.Combine(baseDir, ".venv", "Scripts", "python.exe");
            if (!File.Exists(venvPy))
            {
                string setupBat = Path.Combine(baseDir, "setup.bat");
                if (File.Exists(setupBat))
                {
                    Console.WriteLine("Virtual environment not found. Running setup.bat first...");
                    int setupRc = RunChild("cmd.exe", "/c \"" + setupBat + "\"", baseDir);
                    if (setupRc != 0)
                    {
                        Console.WriteLine("\n[!] Setup failed with exit code " + setupRc + ".");
                        PauseBeforeExit();
                        return setupRc;
                    }
                }
                else
                {
                    Console.WriteLine("[!] Missing .venv\\Scripts\\python.exe and setup.bat in " + baseDir);
                    PauseBeforeExit();
                    return 1;
                }
            }

            string entryPy = Path.Combine(baseDir, "controllable_talknet.py");
            string extraArgs = BuildArgsString(args);
            string pyArgs = "\"" + entryPy + "\" --open-browser" + (string.IsNullOrEmpty(extraArgs) ? "" : " " + extraArgs);

            int rc = RunChild(venvPy, pyArgs, baseDir);
            if (rc != 0)
            {
                Console.WriteLine("\n[!] ControllableTalkNet 2.0 exited with code " + rc + ".");
                Console.WriteLine("[!] If a package is missing, run setup.bat to repair the environment.");
                PauseBeforeExit();
            }
            return rc;
        }

        private static void ReadHostPort(string configPath, ref string host, ref int port)
        {
            if (!File.Exists(configPath)) return;
            try
            {
                string text = File.ReadAllText(configPath);
                Match hm = Regex.Match(text, "\"host\"\\s*:\\s*\"([^\"]+)\"");
                if (hm.Success) host = hm.Groups[1].Value.Trim();
                Match pm = Regex.Match(text, "\"port\"\\s*:\\s*(\\d+)");
                int parsed;
                if (pm.Success && int.TryParse(pm.Groups[1].Value, out parsed) && parsed > 0 && parsed < 65536)
                {
                    port = parsed;
                }
            }
            catch
            {
            }
        }

        private static bool IsPortOpen(string host, int port, int timeoutMs)
        {
            try
            {
                using (TcpClient client = new TcpClient())
                {
                    IAsyncResult ar = client.BeginConnect(host, port, null, null);
                    bool ok = ar.AsyncWaitHandle.WaitOne(timeoutMs);
                    if (!ok) return false;
                    client.EndConnect(ar);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        private static string BuildArgsString(string[] args)
        {
            if (args == null || args.Length == 0) return "";
            string[] quoted = new string[args.Length];
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                quoted[i] = a.Contains(" ") ? "\"" + a.Replace("\"", "\\\"") + "\"" : a;
            }
            return string.Join(" ", quoted);
        }

        private static int RunChild(string exe, string arguments, string workDir)
        {
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = exe,
                Arguments = arguments,
                WorkingDirectory = workDir,
                UseShellExecute = false
            };
            using (Process p = Process.Start(psi))
            {
                if (p == null) return 1;
                p.WaitForExit();
                return p.ExitCode;
            }
        }

        private static void PauseBeforeExit()
        {
            Console.WriteLine("Press any key to close...");
            try
            {
                Console.ReadKey(true);
            }
            catch
            {
            }
        }
    }
}
