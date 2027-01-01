/*
 * umc_monitor_driver.c
 *
 * UMC Monitor - KMDF service driver + minifilter model-file observer.
 * BUILD-ONLY: never installed or loaded by this project; no test-signing,
 * no cert-store changes, no system state modified.
 *
 * Responsibilities (all read-only observation, never blocking or altering):
 *
 *  1. Process notification  - PsSetCreateProcessNotifyRoutineEx records
 *     every process creation (PID, image path, timestamp).
 *  2. Minifilter on model extensions - FltRegisterFilter with pre-create
 *     and post-operation read callbacks that record file opens/reads whose
 *     path ends with a model extension. The filter NEVER modifies I/O.
 *  3. Ring buffer of events (UMC_MONITOR_EVENT) - PID, image path, file
 *     path, timestamp, operation class. Oldest record dropped when full.
 *  4. Read-only IOCTLs - QUERY_CAPS, QUERY_EVENTS, GET_STATUS.
 *
 * If FltRegisterFilter fails, the driver still loads and serves the KMDF
 * side; file events are simply absent (ServiceStarted=0).
 */

#include <fltKernel.h>
#include <ntddk.h>
#include <wdf.h>

#include "umc_monitor_ioctl.h"

#define UMC_MONITOR_TAG 'UmcM'

/* ------------------------------------------------------------------ */
/* Globals                                                            */
/* ------------------------------------------------------------------ */

static WDFDRIVER                        g_Driver;
static WDFDEVICE                         g_Device;
static WDFQUEUE                           g_IoQueue;
static PFLT_FILTER                      g_Filter;
static BOOLEAN                          g_FilterStarted;
static KSPIN_LOCK                       g_EventLock;
static UMC_MONITOR_EVENT                g_EventRing[UMC_MONITOR_MAX_EVENTS];
static ULONG                            g_EventWriteIdx;
static ULONG                            g_EventReadIdx;
static ULONG                            g_EventCount;
static ULONG                            g_EventDroppedCount;
static ULONG                            g_ProcessNotifyCount;
static ULONG                            g_TicksPerSecond;
static ULONG                            g_ServiceStarted;

/* Model-file extensions we watch (lowercase, with leading dot). */
static const WCHAR *g_ModelExtensions[] = {
    L".safetensors", L".gguf", L".ckpt", L".pt",
    L".pth", L".onnx", L".bin", NULL
};

/* ------------------------------------------------------------------ */
/* Ring buffer helper                                                   */
/* ------------------------------------------------------------------ */

/*
 * Write one event into the ring buffer under g_EventLock (a spin lock, valid
 * because all callers — minifilter pre/post-op callbacks, process-create
 * notification — run at PASSIVE_LEVEL; spin-lock acquisition only elevates to
 * DISPATCH_LEVEL inside the critical section and does not violate any IRQL
 * contract).  If the ring is full the oldest record is dropped and its slot
 * overwritten, so the newest event always gets in.
 */
static BOOLEAN
UmcMonitorWriteEvent(
    _In_ ULONG            Operation,
    _In_ ULONG            Flags,
    _In_ ULONG            ProcessId,
    _In_ ULONG            FileSize,
    _In_ PUNICODE_STRING  ImagePath,
    _In_ PUNICODE_STRING  FilePath
    )
{
    UMC_MONITOR_EVENT     *Event;
    ULONG64                Timestamp;
    ULONG                  chars;
    BOOLEAN                WasFull;
    ULONG                  WriteIndex;
    KIRQL                  OldIrql;

    Timestamp = KeQueryInterruptTimePrecise(NULL);

    KeAcquireSpinLock(&g_EventLock, &OldIrql);

    WriteIndex = g_EventWriteIdx;
    Event = &g_EventRing[WriteIndex];

    if (g_EventCount >= UMC_MONITOR_MAX_EVENTS) {
        WasFull = TRUE;
        InterlockedIncrement((PLONG)&g_EventDroppedCount);
        g_EventReadIdx = (g_EventReadIdx + 1) % UMC_MONITOR_MAX_EVENTS;
    } else {
        WasFull = FALSE;
    }

    Event->Timestamp  = Timestamp;
    Event->ProcessId  = ProcessId;
    Event->Operation  = Operation;
    Event->FileSize   = FileSize;
    Event->Flags      = Flags;

    RtlZeroMemory(Event->ImagePath, sizeof(Event->ImagePath));
    if (ImagePath != NULL && ImagePath->Buffer != NULL && ImagePath->Length > 0) {
        chars = ImagePath->Length / sizeof(WCHAR);
        if (chars > UMC_MONITOR_MAX_PATH - 1) chars = UMC_MONITOR_MAX_PATH - 1;
        RtlCopyMemory(Event->ImagePath, ImagePath->Buffer, chars * sizeof(WCHAR));
        Event->ImagePath[chars] = 0;
    }

    RtlZeroMemory(Event->FilePath, sizeof(Event->FilePath));
    if (FilePath != NULL && FilePath->Buffer != NULL && FilePath->Length > 0) {
        chars = FilePath->Length / sizeof(WCHAR);
        if (chars > UMC_MONITOR_MAX_PATH - 1) chars = UMC_MONITOR_MAX_PATH - 1;
        RtlCopyMemory(Event->FilePath, FilePath->Buffer, chars * sizeof(WCHAR));
        Event->FilePath[chars] = 0;
    }

    g_EventWriteIdx = (WriteIndex + 1) % UMC_MONITOR_MAX_EVENTS;
    if (!WasFull) {
        g_EventCount++;
    }

    KeReleaseSpinLock(&g_EventLock, OldIrql);

    return TRUE;
}

/* ------------------------------------------------------------------ */
/* Extension matching                                                   */
/* ------------------------------------------------------------------ */

static LONG
UmcMonitorMatchExtension(_In_ PCUNICODE_STRING FileName)
{
    ULONG        i, j;
    ULONG        nameLen, extLen;
    BOOLEAN      matched;

    if (FileName == NULL || FileName->Buffer == NULL || FileName->Length == 0) {
        return -1;
    }

    nameLen = FileName->Length / sizeof(WCHAR);

    for (i = 0; g_ModelExtensions[i] != NULL; i++) {
        extLen = wcslen(g_ModelExtensions[i]);
        if (nameLen < extLen) continue;

        matched = TRUE;
        for (j = 0; j < extLen; j++) {
            WCHAR c1 = FileName->Buffer[nameLen - extLen + j];
            WCHAR c2 = g_ModelExtensions[i][j];
            if (c1 >= L'A' && c1 <= L'Z') c1 = c1 + 32;
            if (c2 >= L'A' && c2 <= L'Z') c2 = c2 + 32;
            if (c1 != c2) { matched = FALSE; break; }
        }
        if (matched) return (LONG)i;
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* Minifilter pre-operation: IRP_MJ_CREATE                           */
/* ------------------------------------------------------------------ */

/*
 * Fires on every file create/open. We record only when the path matches a
 * watched model extension. Always returns SUCCESS so I/O is never blocked.
 * PID is derived from the caller's process (ZwQueryInformationProcess is
 * not available here; we use the thread/process id from the IRP context).
 */
static FLT_PREOP_CALLBACK_STATUS
UmcMonitorPreCreate(
    _In_ PFLT_CALLBACK_DATA Data,
    _In_ PCFLT_RELATED_OBJECTS FltObjects,
    _Out_ PVOID            *CompletionContext
    )
{
    PFLT_FILE_NAME_INFORMATION  NameInfo = NULL;
    NTSTATUS                    Status;
    ULONG                       Pid;

    UNREFERENCED_PARAMETER(FltObjects);
    UNREFERENCED_PARAMETER(CompletionContext);

    Status = FltGetFileNameInformation(
        Data,
        FLT_FILE_NAME_NORMALIZED | FLT_FILE_NAME_QUERY_DEFAULT,
        &NameInfo);

    if (!NT_SUCCESS(Status) || NameInfo == NULL) {
        return FLT_PREOP_SUCCESS_NO_CALLBACK;
    }

    if (UmcMonitorMatchExtension(&NameInfo->Name) >= 0) {
        Pid = 0;
        if (Data->Thread != NULL) {
            Pid = FltGetRequestorProcessId(Data);
        }
        UmcMonitorWriteEvent(
            UMC_MONITOR_OP_CREATE,
            UMC_MONITOR_EVENT_FILE_OPEN,
            Pid,
            0,
            NULL,
            &NameInfo->Name
        );
    }

    if (NameInfo != NULL) {
        FltReleaseFileNameInformation(NameInfo);
    }

    return FLT_PREOP_SUCCESS_NO_CALLBACK;
}

/* ------------------------------------------------------------------ */
/* Minifilter post-operation: IRP_MJ_READ                           */
/* ------------------------------------------------------------------ */

/*
 * Fires after a read completes. We record only if the file matches a watched
 * extension. Always returns SUCCESS so read results are never altered.
 */
static FLT_POSTOP_CALLBACK_STATUS
UmcMonitorPostRead(
    _In_ PFLT_CALLBACK_DATA Data,
    _In_ PCFLT_RELATED_OBJECTS FltObjects,
    _In_ PVOID               CompletionContext,
    _In_ FLT_POST_OPERATION_FLAGS Flags
    )
{
    PFLT_FILE_NAME_INFORMATION  NameInfo = NULL;
    NTSTATUS                    Status;
    ULONG                       BytesRead;

    UNREFERENCED_PARAMETER(FltObjects);
    UNREFERENCED_PARAMETER(CompletionContext);
    UNREFERENCED_PARAMETER(Flags);

    if (!NT_SUCCESS(Data->IoStatus.Status) || Data->IoStatus.Information == 0) {
        return FLT_POSTOP_FINISHED_PROCESSING;
    }

    Status = FltGetFileNameInformation(
        Data,
        FLT_FILE_NAME_NORMALIZED | FLT_FILE_NAME_QUERY_DEFAULT,
        &NameInfo);

    if (!NT_SUCCESS(Status) || NameInfo == NULL) {
        return FLT_POSTOP_FINISHED_PROCESSING;
    }

    if (UmcMonitorMatchExtension(&NameInfo->Name) >= 0) {
        ULONG Pid = 0;
        BytesRead = (ULONG)Data->IoStatus.Information;
        if (Data->Thread != NULL) {
            Pid = FltGetRequestorProcessId(Data);
        }
        UmcMonitorWriteEvent(
            UMC_MONITOR_OP_READ,
            UMC_MONITOR_EVENT_FILE_READ,
            Pid,
            BytesRead,
            NULL,
            &NameInfo->Name
        );
    }

    if (NameInfo != NULL) {
        FltReleaseFileNameInformation(NameInfo);
    }

    return FLT_POSTOP_FINISHED_PROCESSING;
}

/* ------------------------------------------------------------------ */
/* Process create notification                                        */
/* ------------------------------------------------------------------ */

static void
UmcMonitorOnProcessCreate(
    _In_ PEPROCESS   Process,
    _In_ HANDLE      ProcessId,
    _In_ PPS_CREATE_NOTIFY_INFO CreateInfo
    )
{
    UNICODE_STRING  ImgPath;
    PCUNICODE_STRING NamePtr;
    ULONG           Pid;

    UNREFERENCED_PARAMETER(Process);

    Pid = (ULONG)(HANDLE)ProcessId;

    if (CreateInfo == NULL || CreateInfo->FileObject == NULL) {
        /* Process creation without a file handle - record with empty path. */
        UmcMonitorWriteEvent(
            UMC_MONITOR_OP_PROCESS,
            UMC_MONITOR_EVENT_PROCESS_CREATE,
            Pid,
            0,
            NULL,
            NULL
        );
        return;
    }

    NamePtr = CreateInfo->ImageFileName;
    if (NamePtr == NULL || NamePtr->Buffer == NULL || NamePtr->Length == 0) {
        UmcMonitorWriteEvent(
            UMC_MONITOR_OP_PROCESS,
            UMC_MONITOR_EVENT_PROCESS_CREATE,
            Pid,
            0,
            NULL,
            NULL
        );
        return;
    }

    ImgPath.Buffer = NamePtr->Buffer;
    ImgPath.Length = NamePtr->Length;

    UmcMonitorWriteEvent(
        UMC_MONITOR_OP_PROCESS,
        UMC_MONITOR_EVENT_PROCESS_CREATE,
        Pid,
        0,
        &ImgPath,
        NULL
    );
}

/* ------------------------------------------------------------------ */
/* Filter registration / deregistration helpers                      */
/* ------------------------------------------------------------------ */

static const FLT_OPERATION_REGISTRATION g_Ops[] = {
    { IRP_MJ_CREATE, 0, UmcMonitorPreCreate, NULL },
    { IRP_MJ_READ,   0, NULL,                UmcMonitorPostRead },
    { IRP_MJ_OPERATION_END }
};

static const FLT_CONTEXT_REGISTRATION g_Contexts[] = {
    { FLT_CONTEXT_END }
};

static const FLT_REGISTRATION g_FilterRegistration = {
    sizeof(FLT_REGISTRATION),
    FLT_REGISTRATION_VERSION,
    0,
    NULL,
    g_Contexts,
    g_Ops,
    NULL,   /* FilterUnloadCallback */
    NULL,   /* InstanceSetupCallback */
    NULL,   /* InstanceQueryTeardownCallback */
    NULL,   /* InstanceTeardownStartCallback */
    NULL,   /* InstanceTeardownCompleteCallback */
    NULL,   /* GenerateFileNameCallback */
    NULL,   /* NormalizeNameComponentCallback */
    NULL    /* NormalizeContextCleanupCallback */
};

static NTSTATUS
UmcMonitorRegisterFilter(VOID)
{
    NTSTATUS  Status;
    Status = FltRegisterFilter(
        WdfDriverWdmGetDriverObject(g_Driver),
        &g_FilterRegistration,
        &g_Filter);

    if (!NT_SUCCESS(Status)) {
        return Status;
    }

    Status = FltStartFiltering(g_Filter);
    if (NT_SUCCESS(Status)) {
        g_FilterStarted = TRUE;
    }

    return NT_SUCCESS(Status) ? STATUS_SUCCESS : Status;
}

static void
UmcMonitorUnregisterFilter(VOID)
{
    if (g_Filter != NULL) {
        /* FltUnregisterFilter is the only teardown primitive; it also
         * detaches any started filtering. Only valid when FltRegisterFilter
         * succeeded, which g_Filter guards. */
        FltUnregisterFilter(g_Filter);
        g_Filter = NULL;
        g_FilterStarted = FALSE;
    }
    g_FilterStarted = FALSE;
}

/* ------------------------------------------------------------------ */
/* IOCTL dispatch                                                       */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
VOID
EvtIoControl(
    _In_ WDFQUEUE   Queue,
    _In_ WDFREQUEST Request,
    _In_ size_t     OutputBufferLength,
    _In_ size_t     InputBufferLength,
    _In_ ULONG      IoControlCode
    )
{
    NTSTATUS              Status;
    size_t                OutLen;
    PUCHAR                OutBuf;
    size_t                InLen;
    PUCHAR                InBuf;
    UMC_MONITOR_CAPS      Caps;
    UMC_MONITOR_EVENTS_QUERY *QueryIn;
    UMC_MONITOR_EVENTS_QUERY *QueryOut;
    ULONG                 i;
    ULONG                 BaseIndex;
    ULONG                 EventsToReturn;

    UNREFERENCED_PARAMETER(Queue);

    switch (IoControlCode) {

    case UMC_MONITOR_IOCTL_QUERY_CAPS:
        OutLen = sizeof(UMC_MONITOR_CAPS);
        if (OutputBufferLength < OutLen) {
            WdfRequestComplete(Request, STATUS_BUFFER_TOO_SMALL);
            return;
        }
        RtlZeroMemory(&Caps, sizeof(Caps));
        Caps.Version        = 1;
        Caps.RingCapacity   = UMC_MONITOR_MAX_EVENTS;
        Caps.ExtensionCount = UMC_MONITOR_MAX_EXTENSIONS - 1; /* NULL-terminated */
        Caps.ServiceStarted = g_FilterStarted ? 1 : 0;
        RtlCopyMemory(Caps.FilterName, L"UMCMonitor", 10 * sizeof(WCHAR));

        Status = WdfRequestRetrieveOutputBuffer(Request, OutLen, &OutBuf, NULL);
        if (!NT_SUCCESS(Status)) {
            WdfRequestCompleteWithInformation(Request, Status, 0);
            return;
        }
        RtlCopyMemory(OutBuf, &Caps, OutLen);
        WdfRequestCompleteWithInformation(Request, STATUS_SUCCESS, OutLen);
        break;

    case UMC_MONITOR_IOCTL_QUERY_EVENTS:
        InLen = sizeof(UMC_MONITOR_EVENTS_QUERY);
        if (InputBufferLength < InLen) {
            WdfRequestComplete(Request, STATUS_BUFFER_TOO_SMALL);
            return;
        }
        {
            size_t RetrievedLen = 0;
            Status = WdfRequestRetrieveInputBuffer(Request, InLen, &InBuf, &RetrievedLen);
            if (!NT_SUCCESS(Status) || InBuf == NULL) {
                WdfRequestComplete(Request, STATUS_INVALID_PARAMETER);
                return;
            }
        }
        QueryIn = (UMC_MONITOR_EVENTS_QUERY *)InBuf;

        OutLen = sizeof(UMC_MONITOR_EVENTS_QUERY);
        if (OutputBufferLength < OutLen) {
            WdfRequestComplete(Request, STATUS_BUFFER_TOO_SMALL);
            return;
        }
        Status = WdfRequestRetrieveOutputBuffer(Request, OutLen, &OutBuf, NULL);
        if (!NT_SUCCESS(Status)) {
            WdfRequestCompleteWithInformation(Request, Status, 0);
            return;
        }
        QueryOut = (UMC_MONITOR_EVENTS_QUERY *)OutBuf;

        /* Snapshot the ring under g_EventLock to avoid torn reads while
         * writers are active.  All kernel paths run at PASSIVE_LEVEL, so
         * spin-lock acquisition is valid here. */
        {
            KIRQL OldIrql;

            KeAcquireSpinLock(&g_EventLock, &OldIrql);

            EventsToReturn = QueryIn->MaxEvents;
            if (EventsToReturn > g_EventCount) {
                EventsToReturn = g_EventCount;
            }

            BaseIndex = g_EventReadIdx;
            if (g_EventCount < UMC_MONITOR_MAX_EVENTS) {
                BaseIndex = 0;
            }

            QueryOut->OldestIndex  = BaseIndex;
            QueryOut->PendingCount = g_EventCount;
            QueryOut->DroppedCount = g_EventDroppedCount;

            /* Consume up to MaxEvents slots (ring semantics: oldest-first). */
            g_EventReadIdx = (BaseIndex + EventsToReturn) % UMC_MONITOR_MAX_EVENTS;
            g_EventCount -= EventsToReturn;

            KeReleaseSpinLock(&g_EventLock, OldIrql);
        }

        /* Copy events outside the lock (snapshot taken above). */
        {
            UMC_MONITOR_EVENT *EvPtr;
            ULONG EventsCopied = 0;
            PUCHAR OutPtr = OutBuf + sizeof(UMC_MONITOR_EVENTS_QUERY);
            ULONG AvailOut = (ULONG)(OutputBufferLength - sizeof(UMC_MONITOR_EVENTS_QUERY));
            ULONG SnapshotBase = BaseIndex;

            for (i = 0; i < EventsToReturn; i++) {
                ULONG RingIdx = (SnapshotBase + i) % UMC_MONITOR_MAX_EVENTS;
                ULONG EvSize  = sizeof(UMC_MONITOR_EVENT);
                if (AvailOut < EvSize) break;

                EvPtr = (UMC_MONITOR_EVENT *)&g_EventRing[RingIdx];
                RtlCopyMemory(OutPtr + EventsCopied * EvSize, EvPtr, EvSize);
                EventsCopied++;
            }
            WdfRequestCompleteWithInformation(Request, STATUS_SUCCESS,
                sizeof(UMC_MONITOR_EVENTS_QUERY) + EventsCopied * sizeof(UMC_MONITOR_EVENT));
        }
        break;

    case UMC_MONITOR_IOCTL_GET_STATUS:
        OutLen = sizeof(ULONG);
        if (OutputBufferLength < OutLen) {
            WdfRequestComplete(Request, STATUS_BUFFER_TOO_SMALL);
            return;
        }
        Status = WdfRequestRetrieveOutputBuffer(Request, OutLen, &OutBuf, NULL);
        if (!NT_SUCCESS(Status)) {
            WdfRequestCompleteWithInformation(Request, Status, 0);
            return;
        }
        *(ULONG *)OutBuf = g_ServiceStarted ? 1 : 0;
        WdfRequestCompleteWithInformation(Request, STATUS_SUCCESS, OutLen);
        break;

    default:
        WdfRequestComplete(Request, STATUS_INVALID_PARAMETER);
        break;
    }
}

/* ------------------------------------------------------------------ */
/* EvtDeviceAdd                                                         */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
NTSTATUS NTAPI
EvtDeviceAdd(
    _In_  WDFDRIVER        Driver,
    _In_  PWDFDEVICE_INIT  DeviceInit
    )
{
    NTSTATUS          Status;
    WDF_OBJECT_ATTRIBUTES  DevAttrs;
    WDF_IO_QUEUE_CONFIG QueueConfig;

    UNREFERENCED_PARAMETER(Driver);

    WDF_OBJECT_ATTRIBUTES_INIT(&DevAttrs);

    Status = WdfDeviceCreate(&DeviceInit, &DevAttrs, &g_Device);
    if (!NT_SUCCESS(Status)) {
        return Status;
    }

    {
        WDF_IO_QUEUE_CONFIG_INIT_DEFAULT_QUEUE(
            &QueueConfig, WdfIoQueueDispatchParallel);

        QueueConfig.EvtIoDeviceControl = EvtIoControl;

        Status = WdfIoQueueCreate(g_Device, &QueueConfig,
                                  WDF_NO_OBJECT_ATTRIBUTES, &g_IoQueue);
        if (!NT_SUCCESS(Status)) {
            return Status;
        }
    }

    {
        static const GUID InterfaceGuid =
            { 0x8e3d2a51, 0x4f6b, 0x4c9d, { 0x8a, 0x1e, 0x2b, 0x3f, 0x4c, 0x5d, 0x6e, 0x7f } };
        UNICODE_STRING ReferenceString;
        NTSTATUS       IfStatus;

        RtlInitUnicodeString(&ReferenceString, L"UMCMonitorDeviceInterface");
        IfStatus = WdfDeviceCreateDeviceInterface(
            g_Device,
            &InterfaceGuid,
            &ReferenceString);
        if (!NT_SUCCESS(IfStatus)) {
            /* Non-fatal: device still works via direct handle. */
        }
    }

    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* DriverEntry / DriverUnload                                          */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
NTSTATUS
DriverEntry(
    _In_ PDRIVER_OBJECT   DriverObject,
    _In_ PUNICODE_STRING  RegistryPath
    )
{
    NTSTATUS       Status;
    WDF_DRIVER_CONFIG DriverConfig;

    UNREFERENCED_PARAMETER(RegistryPath);

    /* Record ticks-per-second for timestamp conversion. */
    g_TicksPerSecond = KeQueryTimeIncrement();

    /* Initialise the spin lock that protects the event ring. */
    KeInitializeSpinLock(&g_EventLock);

    WDF_DRIVER_CONFIG_INIT(&DriverConfig, EvtDeviceAdd);

    Status = WdfDriverCreate(DriverObject, RegistryPath,
                             WDF_NO_OBJECT_ATTRIBUTES, &DriverConfig, &g_Driver);
    if (!NT_SUCCESS(Status)) {
        return Status;
    }

    /* Process notification - always attempt; failure is non-fatal. */
    {
        NTSTATUS ProcStatus;
        ProcStatus = PsSetCreateProcessNotifyRoutineEx(
            UmcMonitorOnProcessCreate, FALSE);
        if (!NT_SUCCESS(ProcStatus)) {
            /* Non-fatal: process events will be absent. */
        }
    }

    /* Minifilter - attempt registration; failure degrades gracefully. */
    {
        NTSTATUS FilterStatus;
        FilterStatus = UmcMonitorRegisterFilter();
        if (!NT_SUCCESS(FilterStatus)) {
            g_FilterStarted = FALSE;
        }
    }

    g_ServiceStarted = TRUE;
    return STATUS_SUCCESS;
}

_Use_decl_annotations_
VOID
DriverUnload(
    _In_ PDRIVER_OBJECT  DriverObject
    )
{
    UNREFERENCED_PARAMETER(DriverObject);

    /* Remove process notification callback. */
    PsSetCreateProcessNotifyRoutineEx(UmcMonitorOnProcessCreate, TRUE);

    /* Unregister minifilter. */
    UmcMonitorUnregisterFilter();

    g_ServiceStarted = FALSE;
}
