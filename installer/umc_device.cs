// umc_device.cs - cria/remove ROOT\UMC_VGPU via SetupAPI, sem devcon.
// Uso: umc_device.exe install <inf> | remove | status
using System;
using System.Runtime.InteropServices;
using System.Text;

class UmcDevice {
    static readonly Guid DisplayClass = new Guid("4d36e968-e325-11ce-bfc1-08002be10318");
    const string HardwareId = "ROOT\\UMC_VGPU";
    const int DICD_GENERATE_ID = 1;
    const int SPDRP_HARDWAREID = 1;
    const int DIF_REGISTERDEVICE = 0x19;
    const int DIF_REMOVE = 0x05;
    const int DIGCF_ALLCLASSES = 4;
    const int ERROR_NO_MORE_ITEMS = 259;

    [StructLayout(LayoutKind.Sequential)]
    struct SP_DEVINFO_DATA {
        public int cbSize;
        public Guid ClassGuid;
        public int DevInst;
        public IntPtr Reserved;
    }
    [DllImport("setupapi.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern IntPtr SetupDiCreateDeviceInfoList(ref Guid g, IntPtr hwnd);
    [DllImport("setupapi.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern bool SetupDiCreateDeviceInfo(IntPtr set, string name, ref Guid g,
        string desc, IntPtr hwnd, int flags, ref SP_DEVINFO_DATA data);
    [DllImport("setupapi.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern bool SetupDiSetDeviceRegistryProperty(IntPtr set, ref SP_DEVINFO_DATA data,
        int prop, byte[] buf, int size);
    [DllImport("setupapi.dll", SetLastError=true)]
    static extern bool SetupDiCallClassInstaller(int func, IntPtr set, ref SP_DEVINFO_DATA data);
    [DllImport("newdev.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern bool DiInstallDevice(IntPtr hwnd, IntPtr set, ref SP_DEVINFO_DATA data,
        IntPtr driverInfo, int flags, out bool reboot);
    [DllImport("setupapi.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern IntPtr SetupDiGetClassDevs(IntPtr g, string enumerator, IntPtr hwnd, int flags);
    [DllImport("setupapi.dll", SetLastError=true)]
    static extern bool SetupDiEnumDeviceInfo(IntPtr set, int idx, ref SP_DEVINFO_DATA data);
    [DllImport("setupapi.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern bool SetupDiGetDeviceRegistryProperty(IntPtr set, ref SP_DEVINFO_DATA data,
        int prop, out int type, byte[] buf, int size, out int needed);
    [DllImport("setupapi.dll")]
    static extern bool SetupDiDestroyDeviceInfoList(IntPtr set);

    static SP_DEVINFO_DATA NewData() {
        var d = new SP_DEVINFO_DATA();
        d.cbSize = Marshal.SizeOf(typeof(SP_DEVINFO_DATA));
        return d;
    }
    static int Fail(string what) {
        Console.WriteLine("ERRO " + what + " win32=" + Marshal.GetLastWin32Error());
        return 1;
    }
    static int Install(string inf) {
        Guid g = DisplayClass;
        IntPtr set = SetupDiCreateDeviceInfoList(ref g, IntPtr.Zero);
        if (set == new IntPtr(-1)) return Fail("CreateDeviceInfoList");
        var data = NewData();
        if (!SetupDiCreateDeviceInfo(set, "UMC_VGPU", ref g, null, IntPtr.Zero,
                DICD_GENERATE_ID, ref data)) return Fail("CreateDeviceInfo");
        byte[] hw = Encoding.Unicode.GetBytes(HardwareId + "\0\0");
        if (!SetupDiSetDeviceRegistryProperty(set, ref data, SPDRP_HARDWAREID, hw, hw.Length))
            return Fail("SetHardwareId");
        if (!SetupDiCallClassInstaller(DIF_REGISTERDEVICE, set, ref data))
            return Fail("RegisterDevice");
        bool reboot;
        if (!DiInstallDevice(IntPtr.Zero, set, ref data, IntPtr.Zero, 0, out reboot))
            return Fail("DiInstallDevice");
        Console.WriteLine("dispositivo criado, driver instalado, reboot=" + reboot);
        SetupDiDestroyDeviceInfoList(set);
        return 0;
    }
    static bool Find(out IntPtr set, out SP_DEVINFO_DATA found) {
        set = SetupDiGetClassDevs(IntPtr.Zero, "ROOT", IntPtr.Zero, DIGCF_ALLCLASSES);
        found = NewData();
        for (int i = 0; ; i++) {
            var data = NewData();
            if (!SetupDiEnumDeviceInfo(set, i, ref data)) {
                if (Marshal.GetLastWin32Error() == ERROR_NO_MORE_ITEMS) break;
                continue;
            }
            var buf = new byte[1024]; int type, needed;
            if (SetupDiGetDeviceRegistryProperty(set, ref data, SPDRP_HARDWAREID,
                    out type, buf, buf.Length, out needed)) {
                string hw = Encoding.Unicode.GetString(buf).TrimEnd('\0');
                if (hw.IndexOf(HardwareId, StringComparison.OrdinalIgnoreCase) >= 0) {
                    found = data; return true;
                }
            }
        }
        return false;
    }
    static int Main(string[] args) {
        if (args.Length >= 1 && args[0] == "install" && args.Length == 2) return Install(args[1]);
        if (args.Length == 1 && args[0] == "status") {
            IntPtr set; SP_DEVINFO_DATA data;
            bool ok = Find(out set, out data);
            Console.WriteLine(ok ? "presente ROOT\\UMC_VGPU" : "ausente");
            return ok ? 0 : 2;
        }
        if (args.Length == 1 && args[0] == "remove") {
            IntPtr set; SP_DEVINFO_DATA data;
            if (!Find(out set, out data)) { Console.WriteLine("ausente"); return 0; }
            if (!SetupDiCallClassInstaller(DIF_REMOVE, set, ref data)) return Fail("Remove");
            Console.WriteLine("removido");
            return 0;
        }
        Console.WriteLine("uso: install <inf> | remove | status");
        return 2;
    }
}
