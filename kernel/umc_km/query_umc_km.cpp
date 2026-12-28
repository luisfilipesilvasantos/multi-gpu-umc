/*
 * query_umc_km.cpp
 * User-mode client for IOCTL_UMC_KM_QUERY_CAPS.
 * Enumerates ROOT\UMC_KM device interface, opens it, queries caps.
 * Exit codes: 0 OK, 2 DEVICE_NOT_FOUND, 3 other error.
 */
#include <windows.h>
#include <setupapi.h>
#include <devguid.h>
#include <initguid.h>
#include <stdio.h>
#include <stdlib.h>
#include "umc_km_ioctl.h"

#pragma comment(lib, "setupapi.lib")

/*
 * UMC_KM_DEVICE_INTERFACE_GUID
 * {7C2A3E14-F8B3-4A6D-9E1B-3F5A802D4C77}
 */
DEFINE_GUID(UMC_KM_DEVICE_INTERFACE_GUID,
    0x7C2A3E14, 0xF8B3, 0x4A6D,
    0x9E, 0x1B, 0x3F, 0x5A, 0x80, 0x2D, 0x4C, 0x77);

static void print_win32_error(const char* context, DWORD err)
{
    LPVOID msg = NULL;
    FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
        FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL, err,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        (LPSTR)&msg, 0, NULL);
    fprintf(stderr, "ERROR [%s] Win32=%lu : %s\n",
        context, err, msg ? (char*)msg : "unknown");
    if (msg) LocalFree(msg);
}

int main(void)
{
    HDEVINFO       hDevInfo = INVALID_HANDLE_VALUE;
    SP_DEVICE_INTERFACE_DATA devIfData = {0};
    BOOL           bFound = FALSE;
    BOOL           bOk;

    /* --- enumerate device interfaces --- */
    hDevInfo = SetupDiGetClassDevs(
        &UMC_KM_DEVICE_INTERFACE_GUID,
        NULL, NULL,
        DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);

    if (hDevInfo == INVALID_HANDLE_VALUE) {
        print_win32_error("SetupDiGetClassDevs", GetLastError());
        fprintf(stderr, "DEVICE_NOT_FOUND\n");
        return 2;
    }

    bFound = SetupDiEnumDeviceInterfaces(
        hDevInfo, NULL, &UMC_KM_DEVICE_INTERFACE_GUID, 0, &devIfData);

    if (!bFound) {
        DWORD err = GetLastError();
        SetupDiDestroyDeviceInfoList(hDevInfo);
        if (err == ERROR_NO_MORE_ITEMS) {
            fprintf(stderr, "DEVICE_NOT_FOUND\n");
            return 2;
        }
        print_win32_error("SetupDiEnumDeviceInterfaces", err);
        fprintf(stderr, "DEVICE_NOT_FOUND\n");
        return 2;
    }

    /* --- get device path --- */
    DWORD requiredSize = 0;
    bOk = SetupDiGetDeviceInterfaceDetail(
        hDevInfo, &devIfData, NULL, 0, &requiredSize, NULL);

    if (!bOk && GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        print_win32_error("SetupDiGetDeviceInterfaceDetail (size)", GetLastError());
        SetupDiDestroyDeviceInfoList(hDevInfo);
        fprintf(stderr, "DEVICE_NOT_FOUND\n");
        return 2;
    }

    DWORD devPathSize = requiredSize;
    PSP_DEVICE_INTERFACE_DETAIL_DATA_A detail =
        (PSP_DEVICE_INTERFACE_DETAIL_DATA_A)malloc(devPathSize);
    if (!detail) {
        print_win32_error("malloc", GetLastError());
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 3;
    }
    detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_A);

    bOk = SetupDiGetDeviceInterfaceDetail(
        hDevInfo, &devIfData, detail, devPathSize, NULL, NULL);
    if (!bOk) {
        print_win32_error("SetupDiGetDeviceInterfaceDetail (path)", GetLastError());
        free(detail);
        SetupDiDestroyDeviceInfoList(hDevInfo);
        return 3;
    }

    SetupDiDestroyDeviceInfoList(hDevInfo);

    printf("Device path : %s\n", detail->DevicePath);

    /* --- open device --- */
    HANDLE hDevice = CreateFileA(
        detail->DevicePath,
        GENERIC_READ | GENERIC_WRITE,
        0, NULL, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL, NULL);

    free(detail);

    if (hDevice == INVALID_HANDLE_VALUE) {
        print_win32_error("CreateFile", GetLastError());
        fprintf(stderr, "DEVICE_NOT_FOUND\n");
        return 2;
    }

    /* --- send IOCTL_UMC_KM_QUERY_CAPS --- */
    UMC_KM_CAPS caps;
    DWORD bytesReturned = 0;
    BOOL bQuery = DeviceIoControl(
        hDevice,
        IOCTL_UMC_KM_QUERY_CAPS,
        NULL, 0,
        &caps, sizeof(caps),
        &bytesReturned, NULL);

    if (!bQuery) {
        print_win32_error("DeviceIoControl", GetLastError());
        CloseHandle(hDevice);
        return 3;
    }

    printf("\n--- IOCTL_UMC_KM_QUERY_CAPS result ---\n");
    printf("Version      : %lu\n", caps.Version);
    printf("PoolTotalMB  : %lu\n", caps.PoolTotalMB);
    printf("TierCount    : %lu\n", caps.TierCount);
    printf("Gpu0VRAMMB   : %lu\n", caps.Gpu0VRAMMB);
    printf("Gpu1VRAMMB   : %lu\n", caps.Gpu1VRAMMB);
    printf("RamTierMB    : %lu\n", caps.RamTierMB);
    printf("bytesReturned: %lu (expected %lu)\n", bytesReturned, (DWORD)sizeof(caps));
    printf("----------------------------------------\n");

    CloseHandle(hDevice);
    return 0;
}