/*
 * UMC Virtual GPU — IddCx presentation driver skeleton.
 *
 * Regista o dispositivo ROOT\UMC_VGPU como adaptador de apresentacao.
 * Nao faz compute. Nao faz migracao de memoria. So apresenta frames.
 *
 * Nomes confirmados por grep em:
 *   C:\Program Files (x86)\Windows Kits\10\Include\10.0.22000.0\um\iddcx\1.8\IddCx.h
 *
 * Sem assinatura, sem instalacao nesta fase.
 */

#include <windows.h>
#include <wdf.h>

/* DbgPrintEx e referenciado pelo WdfDriverStubUm.lib.
   O kernel32.lib (Windows 11) o resolve via ntdll — nao e ntdll directo. */
#pragma comment(lib, "kernel32.lib")

#define IDDCX_VERSION_MAJOR 1
#define IDDCX_VERSION_MINOR 8

#include <iddcx.h>

/* ------------------------------------------------------------------ */
/* Estado minimo do adaptador virtual                                 */
/* ------------------------------------------------------------------ */

typedef struct _UMC_ADAPTER_STATE {
    IDDCX_ADAPTER    AdapterObject;
    IDDCX_MONITOR    MonitorObject;
    LONG             RefCount;
    /* Sem buffers de frame nesta fase — so regista o dispositivo. */
} UMC_ADAPTER_STATE, *PUMC_ADAPTER_STATE;

/* ------------------------------------------------------------------ */
/* Callback: adapter init finished                                    */
/* Cria o monitor e reporta a chegada ao sistema.                     */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcAdapterInitFinished(
    IDDCX_ADAPTER AdapterObject,
    const IDARG_IN_ADAPTER_INIT_FINISHED *pInArgs
)
{
    NTSTATUS status = pInArgs->AdapterInitStatus;

    if (!NT_SUCCESS(status)) {
        /* Init falhou — nada a fazer nesta fase minima. */
        return status;
    }

    /* Criar o monitor virtual. */
    WDF_OBJECT_ATTRIBUTES monitorAttrs;
    WDF_OBJECT_ATTRIBUTES_INIT(&monitorAttrs);
    monitorAttrs.ParentObject = NULL;

    IDDCX_MONITOR_INFO monitorInfo = {0};
    monitorInfo.Size = sizeof(IDDCX_MONITOR_INFO);
    monitorInfo.MonitorType = DISPLAYCONFIG_OUTPUT_TECHNOLOGY_OTHER;
    monitorInfo.ConnectorIndex = 0;
    /* Sem descricao EDID — o sistema usa modos default. */
    monitorInfo.MonitorDescription.DataSize = 0;
    monitorInfo.MonitorDescription.pData = NULL;

    IDARG_IN_MONITORCREATE createIn = {0};
    createIn.ObjectAttributes = &monitorAttrs;
    createIn.pMonitorInfo = &monitorInfo;

    IDARG_OUT_MONITORCREATE createOut = {0};
    status = IddCxMonitorCreate(AdapterObject, &createIn, &createOut);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Reportar chegada do monitor ao sistema. */
    IDARG_OUT_MONITORARRIVAL arrivalOut = {0};
    status = IddCxMonitorArrival(createOut.MonitorObject, &arrivalOut);
    return status;
}

/* ------------------------------------------------------------------ */
/* Callback: adapter commit modes                                     */
/* Nesta fase minima, aceita tudo sem fazer nada.                      */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcAdapterCommitModes(
    IDDCX_ADAPTER AdapterObject,
    const IDARG_IN_COMMITMODES *pInArgs
)
{
    UNREFERENCED_PARAMETER(AdapterObject);
    UNREFERENCED_PARAMETER(pInArgs);
    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Ponto de entrada da DLL                                            */
/* ------------------------------------------------------------------ */

BOOL WINAPI DllMain(
    HINSTANCE hinstDLL,
    DWORD fdwReason,
    LPVOID lpvReserved
)
{
    UNREFERENCED_PARAMETER(hinstDLL);
    UNREFERENCED_PARAMETER(fdwReason);
    UNREFERENCED_PARAMETER(lpvReserved);
    return TRUE;
}

/* ------------------------------------------------------------------ */
/* EvtDeviceAdd — chamado quando o sistema adiciona o dispositivo.    */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS
EvtDeviceAdd(
    WDFDRIVER Driver,
    PWDFDEVICE_INIT DeviceInit
)
{
    WDF_OBJECT_ATTRIBUTES deviceAttrs;
    WDFDEVICE device;
    NTSTATUS status;

    UNREFERENCED_PARAMETER(Driver);

    /* Configurar o device para IddCx. */
    IDD_CX_CLIENT_CONFIG clientConfig;
    IDD_CX_CLIENT_CONFIG_INIT(&clientConfig);

    /* Ligar os callbacks minimos. */
    clientConfig.EvtIddCxAdapterInitFinished = UmcAdapterInitFinished;
    clientConfig.EvtIddCxAdapterCommitModes  = UmcAdapterCommitModes;

    status = IddCxDeviceInitConfig(DeviceInit, &clientConfig);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Criar o device WDF. */
    WDF_OBJECT_ATTRIBUTES_INIT(&deviceAttrs);
    status = WdfDeviceCreate(&DeviceInit, &deviceAttrs, &device);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Inicializar o IddCx no device. */
    status = IddCxDeviceInitialize(device);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Inicializar o adaptador async. */
    IDDCX_ADAPTER_CAPS adapterCaps = {0};
    adapterCaps.Size = sizeof(IDDCX_ADAPTER_CAPS);
    adapterCaps.MaxMonitorsSupported = 1;
    adapterCaps.MaxDisplayPipelineRate = 0;
    adapterCaps.StaticDesktopReencodeFrameCount = 0;

    IDARG_IN_ADAPTER_INIT adapterIn = {0};
    adapterIn.WdfDevice = device;
    adapterIn.pCaps = &adapterCaps;
    adapterIn.ObjectAttributes = NULL;

    IDARG_OUT_ADAPTER_INIT adapterOut = {0};
    status = IddCxAdapterInitAsync(&adapterIn, &adapterOut);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* DriverEntry — ponto de entrada do driver WDF.                      */
/* ------------------------------------------------------------------ */

extern "C" _Use_decl_annotations_
__declspec(dllexport)
NTSTATUS
DriverEntry(
    PDRIVER_OBJECT DriverObject,
    PUNICODE_STRING RegistryPath
)
{
    WDF_DRIVER_CONFIG driverConfig;
    WDF_OBJECT_ATTRIBUTES driverAttrs;
    NTSTATUS status;

    UNREFERENCED_PARAMETER(RegistryPath);

    WDF_DRIVER_CONFIG_INIT(&driverConfig, EvtDeviceAdd);

    WDF_OBJECT_ATTRIBUTES_INIT(&driverAttrs);
    driverAttrs.ParentObject = DriverObject;

    status = WdfDriverCreate(
        DriverObject,
        RegistryPath,
        &driverAttrs,
        &driverConfig,
        NULL
    );

    return status;
}