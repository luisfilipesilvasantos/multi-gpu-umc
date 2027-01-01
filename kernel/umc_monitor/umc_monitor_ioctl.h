/*
 * umc_monitor_ioctl.h
 *
 * Shared contract between umc_monitor.sys (KMDF service + minifilter) and
 * the user-mode clients (umc_monitor_svc.exe, umc_monitor_client.exe).
 *
 * All IOCTLs are READ-ONLY by design: the monitor observes the system, it
 * never writes, modifies or blocks anything. Method is always BUFFERED and
 * access is FILE_ANY_ACCESS so an elevated client can query without a
 * special ACL dance.
 *
 * IOCTL codes use FILE_DEVICE_UNKNOWN (0x22, winioctl.h:202) with function
 * codes starting at 0x900 so they cannot collide with the UMDF vGPU driver
 * (0x800-0x802) or the old umc_km driver (0x800/0x801).  The CTL_CODE macro
 * from winioctl.h:271 computes ((DeviceType<<16)|(Access<<14)|(Function<<2)|Method),
 * producing well-defined 32-bit codes such as 0x00222404 for QUERY_CAPS.
 */

#pragma once

#ifdef _WIN32
#include <devioctl.h>
#endif

#define UMC_MONITOR_FILE_DEVICE            FILE_DEVICE_UNKNOWN  /* 0x22 — winioctl.h:202 */

#define UMC_MONITOR_IOCTL_QUERY_CAPS      CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x901, METHOD_BUFFERED, FILE_ANY_ACCESS)
#define UMC_MONITOR_IOCTL_QUERY_EVENTS    CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x902, METHOD_BUFFERED, FILE_ANY_ACCESS)
#define UMC_MONITOR_IOCTL_GET_STATUS      CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x903, METHOD_BUFFERED, FILE_ANY_ACCESS)

#define UMC_MONITOR_MAX_PATH              512   /* wide chars (incl. NUL) */
#define UMC_MONITOR_MAX_EVENTS            4096  /* ring buffer capacity */
#define UMC_MONITOR_MAX_EXTENSION         16    /* incl. leading dot + NUL */
#define UMC_MONITOR_MAX_EXTENSIONS        32    /* distinct model extensions */

/* Event classes — bit flags so one event can carry several kinds. */
#define UMC_MONITOR_EVENT_FILE_OPEN       0x00000001
#define UMC_MONITOR_EVENT_FILE_READ       0x00000002
#define UMC_MONITOR_EVENT_PROCESS_CREATE  0x00000004

/* Operation kinds (mirrors IRP_MJ_* semantics we care about). */
enum UmcMonitorOperation {
    UMC_MONITOR_OP_NONE        = 0,
    UMC_MONITOR_OP_CREATE      = 1,
    UMC_MONITOR_OP_READ        = 2,
    UMC_MONITOR_OP_PROCESS     = 3
};

/* One event record stored in the ring buffer. */
typedef struct UMC_MONITOR_EVENT {
    ULONG64          Timestamp;   /* KeQueryInterruptTimePrecise / 100 ns ticks */
    ULONG            ProcessId;
    ULONG            Operation;   /* enum UmcMonitorOperation */
    ULONG            FileSize;    /* valid for FILE_OPEN (InformationLength) */
    ULONG            Flags;       /* UMC_MONITOR_EVENT_* bits */
    WCHAR            ImagePath[UMC_MONITOR_MAX_PATH];
    WCHAR            FilePath[UMC_MONITOR_MAX_PATH];
} UMC_MONITOR_EVENT;

/* Capability block returned by IOCTL_UMC_MONITOR_QUERY_CAPS. */
typedef struct UMC_MONITOR_CAPS {
    ULONG            Version;
    ULONG            RingCapacity;
    ULONG            ExtensionCount;
    ULONG            ServiceStarted;   /* 1 = FltLoadFilter succeeded */
    WCHAR            FilterName[64];
} UMC_MONITOR_CAPS;

/* Event-query request/response. Client passes how many records it can hold;
 * driver fills what it has (up to min(requested, pending)) in index order
 * (0 = oldest). When the ring is full and the client has not been consuming,
 * the driver drops the oldest record to make room for the newest — the
 * monitor never stalls file I/O waiting for a slow consumer. */
typedef struct UMC_MONITOR_EVENTS_QUERY {
    ULONG            MaxEvents;     /* records the caller can receive */
    ULONG            OldestIndex;   /* index (into the ring) of the oldest live record */
    ULONG            PendingCount;  /* total records produced since driver load */
    ULONG            DroppedCount;  /* records overwritten due to full ring */
} UMC_MONITOR_EVENTS_QUERY;
