#include <windows.h>
#include <setupapi.h>
#include <devguid.h>
#include <stdio.h>
#include <vector>

#pragma comment(lib, "setupapi.lib")

#define IOCTL_UMC_QUERY_POOL CTL_CODE(FILE_DEVICE_UNKNOWN, 0x800, METHOD_BUFFERED, FILE_READ_ACCESS)

/* Interface GUID {AB5C5DF9-30D1-409D-A0AC-A669D58B73BA} */
#define UMC_INTERFACE_GUID {0xAB5C5DF9, 0x30D1, 0x409D, 0xA0, 0xAC, 0xA6, 0x69, 0xD5, 0x8B, 0x73, 0xBA}

typedef struct _UMC_POOL_QUERY_OUTPUT {
    ULONG Version;
    ULONG Gpu0Mb;
    ULONG Gpu1Mb;
    ULONG RamMb;
    ULONG TotalMb;
} UMC_POOL_QUERY_OUTPUT;

static void PrintLastErr(const char *context) {
    DWORD err = GetLastError();
    printf("ERRO em %s: GetLastError=%u (0x%08X)\n", context, err, err);
    printf("  FormatMessage:\n");
    CHAR msg[512];
    DWORD n = FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM,
        NULL, err, 0, msg, sizeof(msg), NULL);
    if (n) printf("  %s", msg);
}

int main() {
    printf("=== query_umc_pool ===\n\n");

    GUID interfaceGuid = UMC_INTERFACE_GUID;

    /* 1. SetupDiGetClassDevs com interface GUID */
    HDEVINFO hDevInfo = SetupDiGetClassDevs(
        &interfaceGuid,
        NULL,
        NULL,
        DIGCF_DEVICEINTERFACE | DIGCF_PRESENT
    );
    if (hDevInfo == INVALID_HANDLE_VALUE) {
        PrintLastErr("SetupDiGetClassDevs");
        return 1;
    }
    printf("SetupDiGetClassDevs: OK\n");

    /* 2. SetupDiEnumDeviceInterfaces — primeiro dispositivo */
    SP_DEVICE_INTERFACE_DATA ifData;
    ifData.cbSize = sizeof(SP_DEVICE_INTERFACE_DATA);

    BOOL found = SetupDiEnumDeviceInterfaces(hDevInfo, NULL, &interfaceGuid, 0, &ifData);
    if (!found) {
        PrintLastErr("SetupDiEnumDeviceInterfaces (index 0)");
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 1;
    }
    printf("SetupDiEnumDeviceInterfaces[0]: OK\n");

    /* 3. Obter tamanho do path */
    DWORD pathLen = 0;
    SetupDiGetDeviceInterfaceDetail(hDevInfo, &ifData, NULL, 0, &pathLen, NULL);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        PrintLastErr("SetupDiGetDeviceInterfaceDetail (size probe)");
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 1;
    }

    /* 4. Obter path completo */
    std::vector<BYTE> buffer(pathLen);
    PSP_DEVICE_INTERFACE_DETAIL_DATA_A detail =
        (PSP_DEVICE_INTERFACE_DETAIL_DATA_A)buffer.data();
    detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_A);

    BOOL ok = SetupDiGetDeviceInterfaceDetail(hDevInfo, &ifData, detail, pathLen, &pathLen, NULL);
    if (!ok) {
        PrintLastErr("SetupDiGetDeviceInterfaceDetail (get path)");
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 1;
    }

    printf("Device path: %s\n\n", detail->DevicePath);

    /* 5. CreateFile */
    HANDLE hDevice = CreateFileA(
        detail->DevicePath,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_EXISTING,
        0,
        NULL
    );
    if (hDevice == INVALID_HANDLE_VALUE) {
        PrintLastErr("CreateFileA");
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 1;
    }
    printf("CreateFileA: OK\n\n");

    /* 6. DeviceIoControl */
    UMC_POOL_QUERY_OUTPUT out;
    ZeroMemory(&out, sizeof(out));
    DWORD bytesReturned = 0;

    BOOL ioctlOk = DeviceIoControl(
        hDevice,
        IOCTL_UMC_QUERY_POOL,
        NULL, 0,
        &out, sizeof(out),
        &bytesReturned,
        NULL
    );

    if (!ioctlOk) {
        PrintLastErr("DeviceIoControl");
        CloseHandle(hDevice);
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 1;
    }

    printf("DeviceIoControl: OK\n");
    printf("  bytesReturned: %u\n", bytesReturned);
    printf("  versao:  %u\n", out.Version);
    printf("  gpu0_mb: %u\n", out.Gpu0Mb);
    printf("  gpu1_mb: %u\n", out.Gpu1Mb);
    printf("  ram_mb:  %u\n", out.RamMb);
    printf("  total_mb: %u\n\n", out.TotalMb);

    CloseHandle(hDevice);
    SetupDiDestroyDeviceInfoList(hDevInfo);

    printf("=== FIM ===\n");
    return 0;
}