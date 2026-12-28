/*
 * umc_km_ioctl.h
 * IOCTL codes and structures shared between umc_km.sys and user-mode clients.
 * Fase 38: QUERY_CAPS only.
 */
#pragma once

#include <devioctl.h>

/*
 * IOCTL_UMC_KM_QUERY_CAPS
 * FileDeviceUnknown base, offset 0x801, METHOD_BUFFERED, read access.
 * Does not collide with IOCTL_UMC_QUERY_POOL (0x800) used by the UMDF driver.
 */
#define IOCTL_UMC_KM_QUERY_CAPS \
    CTL_CODE(FILE_DEVICE_UNKNOWN, 0x801, METHOD_BUFFERED, FILE_ANY_ACCESS)

#define UMC_KM_MAX_TIERS          4
#define UMC_KM_POOL_MB_DEFAULT    61440

typedef struct _UMC_KM_CAPS {
    ULONG  Version;
    ULONG  PoolTotalMB;
    ULONG  TierCount;
    ULONG  Gpu0VRAMMB;
    ULONG  Gpu1VRAMMB;
    ULONG  RamTierMB;
} UMC_KM_CAPS, *PUMC_KM_CAPS;