/*
 * umc_km_driver.c
 * Fase 38 — KMDF skeleton for UMC kernel coordinator.
 * Handles only IOCTL_UMC_KM_QUERY_CAPS. No memory management, no installs.
 *
 * Device: ROOT\UMC_KM
 * Interface GUID: {7C2A3E14-F8B3-4A6D-9E1B-3F5A802D4C77}
 */

#define INITGUID
#include <ntddk.h>
#include <wdf.h>
#include "umc_km_ioctl.h"

#define UMC_KM_DEVICE_NAME    L"\\Device\\UMC_KM"
#define UMC_KM_SYMBOLIC_NAME  L"\\Global\\UMC_KM_Symbolic"

/*
 * UMC_KM_DEVICE_INTERFACE_GUID
 * {0x7C2A3E14, 0xF8B3, 0x4A6D, 0x9E, 0x1B, 0x3F, 0x5A, 0x80, 0x2D, 0x4C, 0x77}
 */
DEFINE_GUID(UMC_KM_DEVICE_INTERFACE_GUID,
    0x7C2A3E14, 0xF8B3, 0x4A6D,
    0x9E, 0x1B, 0x3F, 0x5A, 0x80, 0x2D, 0x4C, 0x77);

/* ----------------------------------------------------------------
 * EvtIoControl — I/O queue callback for IOCTL_UMC_KM_QUERY_CAPS
 * Signature matches EVT_WDF_IO_QUEUE_IO_DEVICE_CONTROL.
 * ---------------------------------------------------------------- */
_IRQL_requires_max_(DISPATCH_LEVEL)
VOID
NTAPI
EvtIoControl(
    _In_ WDFQUEUE    Queue,
    _In_ WDFREQUEST  Request,
    _In_ size_t      OutputBufferLength,
    _In_ size_t      InputBufferLength,
    _In_ ULONG       IoControlCode)
{
    NTSTATUS status;
    size_t   outSize = sizeof(UMC_KM_CAPS);
    size_t   length  = 0;
    PVOID    buffer  = NULL;
    PUMC_KM_CAPS caps = NULL;

    UNREFERENCED_PARAMETER(Queue);
    UNREFERENCED_PARAMETER(InputBufferLength);

    if (IoControlCode != IOCTL_UMC_KM_QUERY_CAPS) {
        WdfRequestCompleteWithInformation(Request,
            STATUS_INVALID_DEVICE_REQUEST, 0);
        return;
    }

    if (OutputBufferLength < outSize) {
        WdfRequestCompleteWithInformation(Request,
            STATUS_BUFFER_TOO_SMALL, outSize);
        return;
    }

    status = WdfRequestRetrieveOutputBuffer(
        Request, outSize, &buffer, &length);
    if (!NT_SUCCESS(status)) {
        WdfRequestCompleteWithInformation(Request, status, 0);
        return;
    }
    if (length < outSize) {
        WdfRequestCompleteWithInformation(Request,
            STATUS_BUFFER_TOO_SMALL, outSize);
        return;
    }

    caps = (PUMC_KM_CAPS)buffer;

    RtlZeroMemory(caps, outSize);
    caps->Version     = 1;
    caps->PoolTotalMB = UMC_KM_POOL_MB_DEFAULT;
    caps->TierCount   = UMC_KM_MAX_TIERS;
    caps->Gpu0VRAMMB  = 16384;   /* RTX 5060 Ti */
    caps->Gpu1VRAMMB  = 12288;   /* RTX 3060   */
    caps->RamTierMB   = 32768;   /* 32 GB RAM  */

    WdfRequestSetInformation(Request, outSize);
    WdfRequestComplete(Request, STATUS_SUCCESS);
}

/* ----------------------------------------------------------------
 * EvtDeviceAdd — create device, add interface, create I/O queue
 * ---------------------------------------------------------------- */
_IRQL_requires_max_(PASSIVE_LEVEL)
NTSTATUS
NTAPI
EvtDeviceAdd(
    _In_     WDFDRIVER       Driver,
    _Inout_  PWDFDEVICE_INIT DeviceInit)
{
    WDF_OBJECT_ATTRIBUTES   attributes;
    NTSTATUS                status;
    WDFDEVICE               device;
    GUID                    interfaceGuid = UMC_KM_DEVICE_INTERFACE_GUID;
    WDF_IO_QUEUE_CONFIG     queueConfig;
    WDFQUEUE                queue;

    UNREFERENCED_PARAMETER(Driver);

    WDF_OBJECT_ATTRIBUTES_INIT(&attributes);

    status = WdfDeviceCreate(&DeviceInit, &attributes, &device);
    if (!NT_SUCCESS(status)) {
        KdPrint(("UMC_KM: WdfDeviceCreate failed 0x%08X\n", status));
        return status;
    }

    status = WdfDeviceCreateDeviceInterface(
        device,
        &interfaceGuid,
        NULL);
    if (!NT_SUCCESS(status)) {
        KdPrint(("UMC_KM: WdfDeviceCreateDeviceInterface failed 0x%08X\n", status));
        return status;
    }

    WDF_IO_QUEUE_CONFIG_INIT_DEFAULT_QUEUE(&queueConfig, WdfIoQueueDispatchParallel);
    queueConfig.EvtIoDeviceControl = EvtIoControl;

    status = WdfIoQueueCreate(device, &queueConfig, WDF_NO_OBJECT_ATTRIBUTES, &queue);
    if (!NT_SUCCESS(status)) {
        KdPrint(("UMC_KM: WdfIoQueueCreate failed 0x%08X\n", status));
        return status;
    }

    KdPrint(("UMC_KM: device created\n"));
    return STATUS_SUCCESS;
}

/* ----------------------------------------------------------------
 * DriverEntry
 * ---------------------------------------------------------------- */
_IRQL_requires_max_(PASSIVE_LEVEL)
NTSTATUS DriverEntry(
    _In_ PDRIVER_OBJECT  DriverObject,
    _In_ PUNICODE_STRING RegistryPath)
{
    WDF_DRIVER_CONFIG  driverConfig;
    NTSTATUS           status;

    UNREFERENCED_PARAMETER(RegistryPath);

    WDF_DRIVER_CONFIG_INIT(&driverConfig, EvtDeviceAdd);

    status = WdfDriverCreate(
        DriverObject,
        RegistryPath,
        WDF_NO_OBJECT_ATTRIBUTES,
        &driverConfig,
        NULL);

    if (!NT_SUCCESS(status)) {
        KdPrint(("UMC_KM: WdfDriverCreate failed 0x%08X\n", status));
        return status;
    }

    KdPrint(("UMC_KM: driver loaded v1\n"));
    return STATUS_SUCCESS;
}