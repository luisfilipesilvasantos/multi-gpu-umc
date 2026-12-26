/*
 * UMC Virtual GPU — IddCx presentation driver skeleton.
 *
 * Regista o dispositivo ROOT\UMC_VGPU como adaptador de apresentacao.
 * Nao faz compute. Nao faz migracao de memoria. So apresenta frames.
 *
 * Nomes confirmados por grep em:
 *   C:\Program Files (x86)\Windows Kits\10\Include\10.0.22000.0\um\iddcx\1.2\IddCx.h
 *
 * Sem assinatura, sem instalacao nesta fase.
 */

#include <windows.h>
#include <wdf.h>
#include <cwchar>
#include <cstdarg>
#include <strsafe.h>
#include <dxgi.h>
#include <dxgi1_4.h>   /* IDXGIFactory4 / CreateDXGIFactory2 — EnumAdapterByLuid */
#include <d3d11.h>
#include <avrt.h>
#include <new>

/* DbgPrintEx e referenciado pelo WdfDriverStubUm.lib.
   O kernel32.lib (Windows 11) o resolve via ntdll — nao e ntdll directo. */
#pragma comment(lib, "kernel32.lib")
/* IddCxSwapChainSetDevice exige um IDXGIDevice; o sample obtem-no com
   CreateDXGIFactory1 + EnumAdapters1 + D3D11CreateDevice. */
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "avrt.lib")

#define IDDCX_VERSION_MAJOR 1
#define IDDCX_VERSION_MINOR 2

#include <iddcx.h>

/* Modo 1920x1080 @ 60 Hz — como no IddSampleDriver. */
static const DWORD kModeWidth  = 1920;
static const DWORD kModeHeight = 1080;
static const DWORD kModeVSync  = 60;
static const DWORD kModeCount  = 1;

/* Regista formato/dimensões apenas no primeiro frame. */
static BOOL g_firstFrameLogged = FALSE;

/* Forward declaration — definida mais abaixo. */
static void UmcLogW(const wchar_t *fmt, ...);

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
/* Swap chain — estrutura de processo de frames (igual ao sample).     */
/* Thread separada adquire buffers, processa (no-op minimo) e         */
/* liberta; paragem limpa por evento de terminacao.                    */
/* ------------------------------------------------------------------ */

typedef struct _UMC_SWAPCHAIN_CONTEXT {
    IDDCX_SWAPCHAIN  SwapChain;          /* objecto IddCx da swap chain */
    HANDLE           hTerminateEvent;    /* sinaliza paragem da thread  */
    HANDLE           hThread;            /* thread de processo          */
    HANDLE           hAvailableBuffer;   /* evento hNextSurfaceAvailable */
    IDXGIDevice     *pDxgiDevice;        /* device DXGI para SetDevice  */
    ID3D11Device    *pD3d11Device;       /* device D3D11 para staging   */
    ID3D11Texture2D *pStagingTexture;    /* staging texture CPU-write   */
} UMC_SWAPCHAIN_CONTEXT;

/* Contexto da swap chain activa (Assign/Unassign). */
static UMC_SWAPCHAIN_CONTEXT *g_pSwapChainCtx = NULL;

/* Cria um IDXGIDevice a partir do LUID do adaptador de render, como no
   sample Direct3DDevice::Init. Devolve tambem o ID3D11Device para uso
   em staging textures (pD3d11DeviceOut pode ser NULL se nao necessario). */
static HRESULT UmcCreateDxgiDevice(LUID AdapterLuid,
                                   IDXGIDevice **ppDevice,
                                   ID3D11Device **ppD3d11DeviceOut)
{
    HRESULT hr;
    IDXGIFactory4 *pFactory = NULL;
    IDXGIAdapter1 *pAdapter = NULL;
    ID3D11Device *pDevice = NULL;
    ID3D11DeviceContext *pContext = NULL;

    *ppDevice = NULL;
    if (ppD3d11DeviceOut != NULL) *ppD3d11DeviceOut = NULL;

    hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&pFactory));
    if (FAILED(hr)) {
        return hr;
    }

    hr = pFactory->EnumAdapterByLuid(AdapterLuid, IID_PPV_ARGS(&pAdapter));
    if (FAILED(hr)) {
        pFactory->Release();
        return hr;
    }

    hr = D3D11CreateDevice(
        pAdapter, D3D_DRIVER_TYPE_UNKNOWN, NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        NULL, 0, D3D11_SDK_VERSION, &pDevice, NULL, &pContext);
    pAdapter->Release();
    pFactory->Release();

    if (FAILED(hr)) {
        return hr;
    }

    hr = pDevice->QueryInterface(IID_PPV_ARGS(ppDevice));
    if (FAILED(hr)) {
        pDevice->Release();
        return hr;
    }

    if (ppD3d11DeviceOut != NULL) {
        *ppD3d11DeviceOut = pDevice;  /* pDevice->Release() removido; caller mantem vivo */
    } else {
        pDevice->Release();
    }

    return hr;
}

/* Thread de processo de frames — loop de acquire/process/release,
   estruturalmente igual ao RunCore do IddSampleDriver. */
static DWORD WINAPI UmcSwapChainThread(LPVOID Context)
{
    UMC_SWAPCHAIN_CONTEXT *ctx = (UMC_SWAPCHAIN_CONTEXT *)Context;

    /* Multimedia Class Scheduler Service — como no sample. */
    DWORD AvTask = 0;
    HANDLE AvTaskHandle = AvSetMmThreadCharacteristicsW(L"Distribution", &AvTask);

    for (;;) {
        IDARG_OUT_RELEASEANDACQUIREBUFFER buffer = {0};
        HRESULT hr = IddCxSwapChainReleaseAndAcquireBuffer(ctx->SwapChain, &buffer);

        if (hr == E_PENDING) {
            /* Sem buffer pronto — espera sinal ou terminacao (timeout 16 ms, como no sample). */
            HANDLE waitHandles[] = { ctx->hAvailableBuffer, ctx->hTerminateEvent };
            DWORD wait = WaitForMultipleObjects(2, waitHandles, FALSE, 16);
            if (wait == WAIT_OBJECT_0 || wait == WAIT_TIMEOUT) {
                continue;   /* volta a tentar obter o buffer */
            } else if (wait == WAIT_OBJECT_0 + 1) {
                break;     /* evento de terminacao — paragem limpa */
            } else {
                break;     /* espera cancelada/desconhecida */
            }
        } else if (SUCCEEDED(hr)) {
            /* Frame acquired: QI para IDXGISurface, GetDesc (primeiro frame),
               Map e pintar canto superior esquerdo 128x128 magenta solido. */
            if (buffer.MetaData.pSurface != NULL) {
                IDXGISurface *pSurface = NULL;
                HRESULT hrSurf = buffer.MetaData.pSurface->QueryInterface(IID_PPV_ARGS(&pSurface));
                if (SUCCEEDED(hrSurf) && pSurface != NULL) {
                    DXGI_SURFACE_DESC surfaceDesc = {0};
                    HRESULT hrDesc = pSurface->GetDesc(&surfaceDesc);

                    /* 1. Primeiro frame: log formato, largura e altura. */
                    if (!g_firstFrameLogged) {
                        g_firstFrameLogged = TRUE;
                        if (SUCCEEDED(hrDesc)) {
                            UmcLogW(L"[SwapChainThread] Surface: Width=%u Height=%u Format=%u",
                                    surfaceDesc.Width, surfaceDesc.Height,
                                    (unsigned)surfaceDesc.Format);
                        } else {
                            UmcLogW(L"[SwapChainThread] Surface: GetDesc failed, hr=0x%08X",
                                    hrDesc);
                        }
                    }

                    /* Usar staging texture: a superficie da swap chain IddCx e GPU-only,
                       Map directo falha com E_FAIL. Copiamos para staging (CPU-write),
                       pintamos, e copiamos de volta. */
                    bool stagingOk = false;
                    if (ctx->pD3d11Device != NULL && ctx->pStagingTexture == NULL) {
                        D3D11_TEXTURE2D_DESC tdDesc = {0};
                        tdDesc.Width            = surfaceDesc.Width;
                        tdDesc.Height           = surfaceDesc.Height;
                        tdDesc.MipLevels        = 1;
                        tdDesc.ArraySize        = 1;
                        tdDesc.SampleDesc.Count = 1;
                        tdDesc.SampleDesc.Quality = 0;
                        tdDesc.Usage            = D3D11_USAGE_STAGING;
                        tdDesc.BindFlags        = 0;
                        tdDesc.CPUAccessFlags   = D3D11_CPU_ACCESS_WRITE | D3D11_CPU_ACCESS_READ;
                        tdDesc.Format           = surfaceDesc.Format;
                        HRESULT hrStg = ctx->pD3d11Device->CreateTexture2D(&tdDesc, NULL, &ctx->pStagingTexture);
                        if (SUCCEEDED(hrStg) && ctx->pStagingTexture != NULL) {
                            UmcLogW(L"[SwapChainThread] Staging texture created %ux%u",
                                    surfaceDesc.Width, surfaceDesc.Height);
                            stagingOk = true;
                        } else {
                            UmcLogW(L"[SwapChainThread] CreateTexture2D staging failed hr=0x%08X", hrStg);
                        }
                    } else if (ctx->pStagingTexture != NULL) {
                        stagingOk = true;
                    }

                    if (stagingOk) {
                        ID3D11DeviceContext *pCtx = NULL;
                        ctx->pD3d11Device->GetImmediateContext(&pCtx);

                        ID3D11Texture2D *pSurfTex = NULL;
                        HRESULT hrQI = pSurface->QueryInterface(IID_PPV_ARGS(&pSurfTex));
                        if (SUCCEEDED(hrQI) && pSurfTex != NULL) {
                            /* GPU -> staging */
                            pCtx->CopyResource(ctx->pStagingTexture, pSurfTex);

                            /* Map staging para escrita */
                            D3D11_MAPPED_SUBRESOURCE mapSub = {0};
                            HRESULT hrMap = pCtx->Map(ctx->pStagingTexture, 0, D3D11_MAP_WRITE, 0, &mapSub);
                            if (SUCCEEDED(hrMap) && mapSub.pData != NULL) {
                                const UINT kPatchSize = 128;
                                BYTE *pixels = (BYTE *)mapSub.pData;
                                UINT rowBytes = mapSub.RowPitch;
                                UINT patchHeight = (surfaceDesc.Height < kPatchSize)
                                                   ? surfaceDesc.Height : kPatchSize;
                                UINT patchWidthPx = (kPatchSize < surfaceDesc.Width) ? kPatchSize : surfaceDesc.Width;
                                UINT patchWidth   = patchWidthPx * 4;
                                if (patchWidth > rowBytes) patchWidth = rowBytes;

                                for (UINT y = 0; y < patchHeight; y++) {
                                    BYTE *row = pixels + (UINT_PTR)y * rowBytes;
                                    for (UINT x = 0; x < patchWidth; x += 4) {
                                        row[x + 0] = 255; /* B */
                                        row[x + 1] = 0;   /* G */
                                        row[x + 2] = 255; /* R — magenta */
                                        row[x + 3] = 255; /* A */
                                    }
                                }
                                pCtx->Unmap(ctx->pStagingTexture, 0);
                            } else {
                                UmcLogW(L"[SwapChainThread] Staging Map failed hr=0x%08X", hrMap);
                            }

                            /* staging -> GPU (mesmo pSurfTex, ainda vivo) */
                            pCtx->CopyResource(pSurfTex, ctx->pStagingTexture);
                            pSurfTex->Release();

                            /* Paint OK: só depois de staging->GPU copy bem-sucedida e sem falha de Map. */
                            static LONG g_paintLogged = 0;
                            if (SUCCEEDED(hrMap) && InterlockedCompareExchange(&g_paintLogged, 1, 0) == 0) {
                                UmcLogW(L"[SwapChainThread] Paint OK (staging round-trip)");
                            }
                        }
                        pCtx->Release();
                    } else {
                        UmcLogW(L"[SwapChainThread] Staging not available, skipping paint");
                    }
                    pSurface->Release();
                } else {
                    /* 3. Falha ao obter superficie: log e continua frame normal. */
                    UmcLogW(L"[SwapChainThread] QueryInterface IDXGISurface failed, hr=0x%08X",
                            hrSurf);
                }
            }

            /* Marcar o frame como terminado — se falhar, sair do loop. */
            HRESULT hrFrame = IddCxSwapChainFinishedProcessingFrame(ctx->SwapChain);
            if (FAILED(hrFrame)) {
                break;
            }
        } else {
            /* Swap chain abandonada (ex.: DXGI_ERROR_ACCESS_LOST). */
            break;
        }
    }

    /* Como no sample: elimina a swap chain ao terminar o loop para o
       sistema poder fornecer uma nova, se necessario. */
    WdfObjectDelete((WDFOBJECT)ctx->SwapChain);
    ctx->SwapChain = NULL;

    AvRevertMmThreadCharacteristics(AvTaskHandle);
    return 0;
}

/* Guarda para garantir que IddCxAdapterInitAsync e chamado apenas uma vez,
   mesmo apos resume de sono (D0Entry pode ser chamado mais do que uma vez). */
static LONG g_adapterInitStarted = 0;

/* Preenche DISPLAYCONFIG_VIDEO_SIGNAL_INFO, igual ao sample FillSignalInfo. */
static void UmcFillSignalInfo(
    DISPLAYCONFIG_VIDEO_SIGNAL_INFO *mode,
    DWORD width, DWORD height, DWORD vsync, BOOL bMonitorMode
)
{
    mode->totalSize.cx = mode->activeSize.cx = (LONG)width;
    mode->totalSize.cy = mode->activeSize.cy = (LONG)height;

    mode->AdditionalSignalInfo.vSyncFreqDivider = bMonitorMode ? 0 : 1;
    mode->AdditionalSignalInfo.videoStandard    = 255;

    mode->vSyncFreq.Numerator   = vsync;
    mode->vSyncFreq.Denominator = 1;
    mode->hSyncFreq.Numerator   = vsync * height;
    mode->hSyncFreq.Denominator = 1;

    mode->scanLineOrdering = DISPLAYCONFIG_SCANLINE_ORDERING_PROGRESSIVE;

    mode->pixelRate = (UINT64)vsync * (UINT64)width * (UINT64)height;
}

static IDDCX_MONITOR_MODE UmcCreateMonitorMode(
    DWORD width, DWORD height, DWORD vsync, IDDCX_MONITOR_MODE_ORIGIN origin
)
{
    IDDCX_MONITOR_MODE mode = {0};
    mode.Size   = sizeof(mode);
    mode.Origin = origin;
    UmcFillSignalInfo(&mode.MonitorVideoSignalInfo, width, height, vsync, TRUE);
    return mode;
}

static IDDCX_TARGET_MODE UmcCreateTargetMode(DWORD width, DWORD height, DWORD vsync)
{
    IDDCX_TARGET_MODE mode = {0};
    mode.Size = sizeof(mode);
    UmcFillSignalInfo(&mode.TargetVideoSignalInfo.targetVideoSignalInfo, width, height, vsync, FALSE);
    return mode;
}

/* ------------------------------------------------------------------ */
/* Log para ficheiro publico — append, com handle fechado sempre.     */
/* ------------------------------------------------------------------ */

#define UMC_LOG_PATH L"C:\\Users\\Public\\umc_vgpu.log"

static void UmcLogW(const wchar_t *fmt, ...)
{
    va_list args;
    wchar_t msg[512];
    va_start(args, fmt);
    StringCchVPrintfW(msg, _countof(msg), fmt, args);
    va_end(args);

    HANDLE hFile = CreateFileW(
        UMC_LOG_PATH,
        FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        return;
    }

    /* Separar entradas com CRLF, excepto na primeira (ficheiro vazio). */
    DWORD fileSize = GetFileSize(hFile, NULL);
    if (fileSize != INVALID_FILE_SIZE && fileSize > 0) {
        DWORD wr = 0;
        wchar_t prefix[] = L"\r\n";
        WriteFile(hFile, prefix, (DWORD)(sizeof(prefix) - sizeof(prefix[0])), &wr, NULL);
    }
    DWORD wr = 0;
    WriteFile(hFile, msg, (DWORD)(lstrlenW(msg) * sizeof(wchar_t)), &wr, NULL);
    FlushFileBuffers(hFile);
    CloseHandle(hFile);
}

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

    UmcLogW(L"[InitFinished] entered, AdapterInitStatus=0x%08X", status);

    if (!NT_SUCCESS(status)) {
        /* Init falhou — nada a fazer nesta fase minima. */
        return status;
    }

    /* Criar o monitor virtual. */
    WDF_OBJECT_ATTRIBUTES monitorAttrs;
    WDF_OBJECT_ATTRIBUTES_INIT(&monitorAttrs);
    monitorAttrs.ParentObject = AdapterObject;

    /* IDDCX_MONITOR_INFO como no sample IddSampleDriver. */
    IDDCX_MONITOR_INFO monitorInfo = {0};
    monitorInfo.Size = sizeof(IDDCX_MONITOR_INFO);
    monitorInfo.MonitorType = DISPLAYCONFIG_OUTPUT_TECHNOLOGY_HDMI;
    monitorInfo.ConnectorIndex = 0;

    /* EDID do IddSampleDriver — Dell S2719DGF modificado, 128 bytes, byte a byte. */
    static const BYTE kEdidBlock[] = {
        0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0x00,0x10,0xAC,0xE6,0xD0,0x55,0x5A,0x4A,0x30,0x24,0x1D,0x01,
        0x04,0xA5,0x3C,0x22,0x78,0xFB,0x6C,0xE5,0xA5,0x55,0x50,0xA0,0x23,0x0B,0x50,0x54,0x00,0x02,0x00,
        0xD1,0xC0,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x58,0xE3,0x00,
        0xA0,0xA0,0xA0,0x29,0x50,0x30,0x20,0x35,0x00,0x55,0x50,0x21,0x00,0x00,0x1A,0x00,0x00,0x00,0xFF,
        0x00,0x37,0x4A,0x51,0x58,0x42,0x59,0x32,0x0A,0x20,0x20,0x20,0x20,0x20,0x00,0x00,0x00,0xFC,0x00,
        0x53,0x32,0x37,0x31,0x39,0x44,0x47,0x46,0x0A,0x20,0x20,0x20,0x20,0x00,0x00,0x00,0xFD,0x00,0x28,
        0x9B,0xFA,0xFA,0x40,0x01,0x0A,0x20,0x20,0x20,0x20,0x20,0x20,0x00,0x2C
    };

    monitorInfo.MonitorDescription.Type     = IDDCX_MONITOR_DESCRIPTION_TYPE_EDID;
    monitorInfo.MonitorDescription.Size     = sizeof(IDDCX_MONITOR_DESCRIPTION);
    monitorInfo.MonitorDescription.DataSize = (DWORD)sizeof(kEdidBlock);
    monitorInfo.MonitorDescription.pData    = (BYTE*)kEdidBlock;

    /* Loga MonitorInfo antes do MonitorCreate — diagnostica Size/Type/Connector/Description. */
    UmcLogW(L"[InitFinished] MonitorInfo.Size=%u sizeof(IDDCX_MONITOR_INFO)=%u Type=%u ConnectorIndex=%u",
            monitorInfo.Size, (unsigned)sizeof(IDDCX_MONITOR_INFO),
            (unsigned)monitorInfo.MonitorType, (unsigned)monitorInfo.ConnectorIndex);
    UmcLogW(L"[InitFinished] MonitorInfo.Desc.Type=%u Size=%u DataSize=%u pData=%p",
            (unsigned)monitorInfo.MonitorDescription.Type,
            (unsigned)monitorInfo.MonitorDescription.Size,
            (unsigned)monitorInfo.MonitorDescription.DataSize,
            monitorInfo.MonitorDescription.pData);

    /* ContainerId obrigatorio — IddCxMonitorArrival exige GUID valido. */
    CoCreateGuid(&monitorInfo.MonitorContainerId);

    IDARG_IN_MONITORCREATE createIn = {0};
    createIn.ObjectAttributes = &monitorAttrs;
    createIn.pMonitorInfo = &monitorInfo;

    IDARG_OUT_MONITORCREATE createOut = {0};
    status = IddCxMonitorCreate(AdapterObject, &createIn, &createOut);
    UmcLogW(L"[InitFinished] IddCxMonitorCreate status=0x%08X", status);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Reportar chegada do monitor ao sistema. */
    IDARG_OUT_MONITORARRIVAL arrivalOut = {0};
    status = IddCxMonitorArrival(createOut.MonitorObject, &arrivalOut);
    UmcLogW(L"[InitFinished] IddCxMonitorArrival status=0x%08X", status);
    return status;
}

/* ------------------------------------------------------------------ */
/* ParseMonitorDescription                                             */
/* Modos monitor 1920x1080@60 — como no sample, com counts correctos.  */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcParseMonitorDescription(
    const IDARG_IN_PARSEMONITORDESCRIPTION *pInArgs,
    IDARG_OUT_PARSEMONITORDESCRIPTION *pOutArgs
)
{
    pOutArgs->MonitorModeBufferOutputCount = kModeCount;

    if (pInArgs->MonitorModeBufferInputCount < kModeCount) {
        /* Pedido apenas o count — buffer demasiado pequeno. */
        return (pInArgs->MonitorModeBufferInputCount > 0)
            ? STATUS_BUFFER_TOO_SMALL : STATUS_SUCCESS;
    }

    if (pInArgs->pMonitorModes != NULL) {
        pInArgs->pMonitorModes[0] = UmcCreateMonitorMode(
            kModeWidth, kModeHeight, kModeVSync, IDDCX_MONITOR_MODE_ORIGIN_MONITORDESCRIPTOR);
    }

    pOutArgs->PreferredMonitorModeIdx = 0;
    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* MonitorGetDefaultDescriptionModes                                   */
/* Modos default 1920x1080@60 — como no sample, com counts correctos.  */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcMonitorGetDefaultDescriptionModes(
    IDDCX_MONITOR MonitorObject,
    const IDARG_IN_GETDEFAULTDESCRIPTIONMODES *pInArgs,
    IDARG_OUT_GETDEFAULTDESCRIPTIONMODES *pOutArgs
)
{
    UNREFERENCED_PARAMETER(MonitorObject);

    if (pInArgs->DefaultMonitorModeBufferInputCount == 0) {
        /* Pedido apenas o count. */
        pOutArgs->DefaultMonitorModeBufferOutputCount = kModeCount;
    } else {
        if (pInArgs->pDefaultMonitorModes != NULL) {
            pInArgs->pDefaultMonitorModes[0] = UmcCreateMonitorMode(
                kModeWidth, kModeHeight, kModeVSync, IDDCX_MONITOR_MODE_ORIGIN_DRIVER);
        }
        pOutArgs->DefaultMonitorModeBufferOutputCount = kModeCount;
        pOutArgs->PreferredMonitorModeIdx             = 0;
    }

    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* MonitorQueryTargetModes                                             */
/* Modos alvo 1920x1080@60 — como no sample, com counts correctos.      */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcMonitorQueryTargetModes(
    IDDCX_MONITOR MonitorObject,
    const IDARG_IN_QUERYTARGETMODES *pInArgs,
    IDARG_OUT_QUERYTARGETMODES *pOutArgs
)
{
    UNREFERENCED_PARAMETER(MonitorObject);

    pOutArgs->TargetModeBufferOutputCount = kModeCount;

    if (pInArgs->TargetModeBufferInputCount >= kModeCount &&
        pInArgs->pTargetModes != NULL) {
        pInArgs->pTargetModes[0] = UmcCreateTargetMode(
            kModeWidth, kModeHeight, kModeVSync);
    }

    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Callback: MonitorAssignSwapChain                                    */
/* Igual ao IddSampleDriver: cria a estrutura de contexto, obtem o     */
/* IDXGIDevice minimo (D3D11CreateDevice), liga a swap chain ao        */
/* dispositivo e lanca a thread de processo de frames.                 */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcMonitorAssignSwapChain(
    IDDCX_MONITOR MonitorObject,
    const IDARG_IN_SETSWAPCHAIN *pInArgs
)
{
    UNREFERENCED_PARAMETER(MonitorObject);

    UmcLogW(L"[AssignSwapChain] entered");

    /* Contexto de swap chain — como no sample, C++ new/delete. */
    UMC_SWAPCHAIN_CONTEXT *ctx = new (std::nothrow) UMC_SWAPCHAIN_CONTEXT;
    if (ctx == NULL) {
        UmcLogW(L"[AssignSwapChain] new failed");
        return STATUS_INSUFFICIENT_RESOURCES;
    }

    ctx->SwapChain = pInArgs->hSwapChain;
    ctx->hAvailableBuffer = pInArgs->hNextSurfaceAvailable;
    ctx->hTerminateEvent = NULL;
    ctx->hThread = NULL;
    ctx->pDxgiDevice = NULL;
    ctx->pD3d11Device = NULL;
    ctx->pStagingTexture = NULL;

    /* IDXGIDevice para IddCxSwapChainSetDevice; ID3D11Device para staging. */
    HRESULT hr = UmcCreateDxgiDevice(pInArgs->RenderAdapterLuid,
                                     &ctx->pDxgiDevice,
                                     &ctx->pD3d11Device);
    if (FAILED(hr)) {
        UmcLogW(L"[AssignSwapChain] UmcCreateDxgiDevice failed hr=0x%08X", hr);
        WdfObjectDelete((WDFOBJECT)ctx->SwapChain);
        delete ctx;
        return HRESULT_CODE(hr);
    }

    /* Associar a swap chain ao device DXGI (obrigatorio antes de processar).
       0x887A0026 (ACCESS_LOST) e transiente: o adapter ainda esta a terminar
       IddCxAdapterInitAsync. Retry com delay pequeno resolve. */
    IDARG_IN_SWAPCHAINSETDEVICE setDevice = {0};
    setDevice.pDevice = ctx->pDxgiDevice;

    const int kMaxRetries = 3;
    const DWORD kRetryDelayMs = 50;

    for (int attempt = 0; attempt <= kMaxRetries; attempt++) {
        hr = IddCxSwapChainSetDevice(ctx->SwapChain, &setDevice);

        if (SUCCEEDED(hr)) {
            if (attempt > 0) {
                UmcLogW(L"[AssignSwapChain] SetDevice succeeded after %d retries", attempt);
            }
            break;
        }

        if (hr == DXGI_ERROR_ACCESS_LOST && attempt < kMaxRetries) {
            UmcLogW(L"[AssignSwapChain] SetDevice ACCESS_LOST, retrying in %ums (attempt %d/%d)",
                    kRetryDelayMs, attempt + 1, kMaxRetries);
            Sleep(kRetryDelayMs);
        } else {
            UmcLogW(L"[AssignSwapChain] IddCxSwapChainSetDevice failed hr=0x%08X", hr);
            ctx->pDxgiDevice->Release();
            WdfObjectDelete((WDFOBJECT)ctx->SwapChain);
            delete ctx;
            return HRESULT_CODE(hr);
        }
    }

    /* Evento de terminacao e thread de processo de frames —
       como no sample SwapChainProcessor: o loop termina por evento,
       a thread chama WdfObjectDelete e sai. */
    ctx->hTerminateEvent = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (ctx->hTerminateEvent == NULL) {
        UmcLogW(L"[AssignSwapChain] CreateEvent failed err=%u", GetLastError());
        ctx->pDxgiDevice->Release();
        WdfObjectDelete((WDFOBJECT)ctx->SwapChain);
        delete ctx;
        return HRESULT_CODE(hr);
    }

    ctx->hThread = CreateThread(NULL, 0, UmcSwapChainThread, ctx, 0, NULL);
    if (ctx->hThread == NULL) {
        UmcLogW(L"[AssignSwapChain] CreateThread failed err=%u", GetLastError());
        CloseHandle(ctx->hTerminateEvent);
        ctx->hTerminateEvent = NULL;
        ctx->pDxgiDevice->Release();
        WdfObjectDelete((WDFOBJECT)ctx->SwapChain);
        delete ctx;
        return HRESULT_CODE(hr);
    }

    /* Guardar o contexto para o Unassign poder parar a thread. */
    g_pSwapChainCtx = ctx;

    UmcLogW(L"[AssignSwapChain] swap chain active, thread started");
    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Callback: MonitorUnassignSwapChain                                  */
/* Igual ao IddSampleDriver: sinaliza terminacao, espera a thread,     */
/* fecha os handles e liberta o contexto.                              */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS NTAPI
UmcMonitorUnassignSwapChain(
    IDDCX_MONITOR MonitorObject
)
{
    UNREFERENCED_PARAMETER(MonitorObject);

    UmcLogW(L"[UnassignSwapChain] entered");

    UMC_SWAPCHAIN_CONTEXT *ctx = g_pSwapChainCtx;
    g_pSwapChainCtx = NULL;

    if (ctx != NULL) {
        /* Sinalizar terminacao e esperar a thread (como no dtor do sample). */
        SetEvent(ctx->hTerminateEvent);
        WaitForSingleObject(ctx->hThread, INFINITE);

        CloseHandle(ctx->hThread);
        CloseHandle(ctx->hTerminateEvent);
        if (ctx->pStagingTexture != NULL) ctx->pStagingTexture->Release();
        if (ctx->pD3d11Device != NULL)   ctx->pD3d11Device->Release();
        ctx->pDxgiDevice->Release();
        delete ctx;
    }

    UmcLogW(L"[UnassignSwapChain] swap chain unassigned");
    return STATUS_SUCCESS;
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
/* EvtDeviceD0Entry — chamado quando o dispositivo entra em D0.        */
/* Inicia o adaptador IddCx UMA vez apenas (guarda por flag).          */
/* ------------------------------------------------------------------ */

_Use_decl_annotations_
static NTSTATUS
EvtDeviceD0Entry(
    WDFDEVICE Device,
    WDF_POWER_DEVICE_STATE PreviousState
)
{
    NTSTATUS status;

    UNREFERENCED_PARAMETER(PreviousState);

    UmcLogW(L"[EvtDeviceD0Entry] entered, PreviousState=%d", (int)PreviousState);

    /* InterlockedCompareExchange para garantir que apenas uma chamada
       prossegue mesmo se D0Entry for invocado mais que uma vez. */
    if (InterlockedCompareExchange(&g_adapterInitStarted, 1, 0) != 0) {
        UmcLogW(L"[EvtDeviceD0Entry] already started, skipping");
        return STATUS_SUCCESS;
    }

    /* Capabilities do adaptador — confirmado no header IddCx 1.2:
       IDDCX_ADAPTER_CAPS tem Size, Flags (IDDCX_ADAPTER_FLAGS),
       MaxDisplayPipelineRate, MaxMonitorsSupported.
       O campo chama-se Flags, nao AdapterFlags. */
    IDDCX_ADAPTER_CAPS caps = {0};
    caps.Size = sizeof(IDDCX_ADAPTER_CAPS);
    caps.Flags = IDDCX_ADAPTER_FLAGS_NONE;
    caps.MaxMonitorsSupported = 1;

    /* Diagnostics do endpoint — como no sample oficial IddSampleDriver. */
    IDDCX_ENDPOINT_VERSION version = {0};
    version.Size = sizeof(IDDCX_ENDPOINT_VERSION);
    version.MajorVer = 1;

    caps.EndPointDiagnostics.Size = sizeof(caps.EndPointDiagnostics);
    caps.EndPointDiagnostics.GammaSupport = IDDCX_FEATURE_IMPLEMENTATION_NONE;
    caps.EndPointDiagnostics.TransmissionType = IDDCX_TRANSMISSION_TYPE_WIRED_OTHER;
    caps.EndPointDiagnostics.pEndPointFriendlyName = L"UMC Virtual Display";
    caps.EndPointDiagnostics.pEndPointModelName = L"UMC VGPU Model";
    caps.EndPointDiagnostics.pEndPointManufacturerName = L"UMC";
    caps.EndPointDiagnostics.pHardwareVersion = &version;
    caps.EndPointDiagnostics.pFirmwareVersion = &version;

    /* ObjectAttributes com Device como parent — como no sample oficial. */
    WDF_OBJECT_ATTRIBUTES adapterAttrs;
    WDF_OBJECT_ATTRIBUTES_INIT(&adapterAttrs);
    adapterAttrs.ParentObject = Device;

    IDARG_IN_ADAPTER_INIT adapterInit = {0};
    IDARG_OUT_ADAPTER_INIT adapterOut = {0};

    adapterInit.WdfDevice = Device;
    adapterInit.pCaps = &caps;
    adapterInit.ObjectAttributes = &adapterAttrs;

    UmcLogW(L"[EvtDeviceD0Entry] pCaps.Size=%u Flags=0x%08X MaxMonitors=%u",
          caps.Size, (unsigned)caps.Flags, caps.MaxMonitorsSupported);

    status = IddCxAdapterInitAsync(&adapterInit, &adapterOut);
    UmcLogW(L"[EvtDeviceD0Entry] IddCxAdapterInitAsync status=0x%08X", status);

    return status;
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
    WDF_PNPPOWER_EVENT_CALLBACKS pnpCallbacks;
    WDFDEVICE device;
    NTSTATUS status;

    UNREFERENCED_PARAMETER(Driver);

    /* Configurar o device para IddCx. */
    IDD_CX_CLIENT_CONFIG clientConfig;
    IDD_CX_CLIENT_CONFIG_INIT(&clientConfig);

    /* Ligar todos os callbacks obrigatorios (IddCx 1.2).
       Campos I2C, gamma e OPM ficam NULL — opcionais nesta fase. */
    clientConfig.EvtIddCxAdapterInitFinished                   = UmcAdapterInitFinished;
    clientConfig.EvtIddCxAdapterCommitModes                      = UmcAdapterCommitModes;
    clientConfig.EvtIddCxParseMonitorDescription                 = UmcParseMonitorDescription;
    clientConfig.EvtIddCxMonitorGetDefaultDescriptionModes       = UmcMonitorGetDefaultDescriptionModes;
    clientConfig.EvtIddCxMonitorQueryTargetModes                 = UmcMonitorQueryTargetModes;
    clientConfig.EvtIddCxMonitorAssignSwapChain                  = UmcMonitorAssignSwapChain;
    clientConfig.EvtIddCxMonitorUnassignSwapChain                = UmcMonitorUnassignSwapChain;

    UmcLogW(L"[EvtDeviceAdd] entered");

    /* Diagnosticar o C000000D: tamanho da struct, sizeof e callbacks. */
    UmcLogW(L"[EvtDeviceAdd] clientConfig.Size=%u sizeof(IDD_CX_CLIENT_CONFIG)=%u",
            clientConfig.Size, (unsigned)sizeof(IDD_CX_CLIENT_CONFIG));
    UmcLogW(L"[EvtDeviceAdd] cb AdapterInitFinished=%p AdapterCommitModes=%p",
            clientConfig.EvtIddCxAdapterInitFinished, clientConfig.EvtIddCxAdapterCommitModes);
    UmcLogW(L"[EvtDeviceAdd] cb ParseMonitorDescription=%p GetDefaultDescriptionModes=%p",
            clientConfig.EvtIddCxParseMonitorDescription, clientConfig.EvtIddCxMonitorGetDefaultDescriptionModes);
    UmcLogW(L"[EvtDeviceAdd] cb QueryTargetModes=%p AssignSwapChain=%p",
            clientConfig.EvtIddCxMonitorQueryTargetModes, clientConfig.EvtIddCxMonitorAssignSwapChain);
    UmcLogW(L"[EvtDeviceAdd] cb UnassignSwapChain=%p DeviceIoControl=%p",
            clientConfig.EvtIddCxMonitorUnassignSwapChain, clientConfig.EvtIddCxDeviceIoControl);

    status = IddCxDeviceInitConfig(DeviceInit, &clientConfig);
    UmcLogW(L"[EvtDeviceAdd] IddCxDeviceInitConfig status=0x%08X", status);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Registar o callback D0Entry antes de criar o device. */
    WDF_PNPPOWER_EVENT_CALLBACKS_INIT(&pnpCallbacks);
    pnpCallbacks.EvtDeviceD0Entry = EvtDeviceD0Entry;
    WdfDeviceInitSetPnpPowerEventCallbacks(DeviceInit, &pnpCallbacks);

    /* Criar o device WDF. */
    WDF_OBJECT_ATTRIBUTES_INIT(&deviceAttrs);
    status = WdfDeviceCreate(&DeviceInit, &deviceAttrs, &device);
    UmcLogW(L"[EvtDeviceAdd] WdfDeviceCreate status=0x%08X", status);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    /* Inicializar o IddCx no device. */
    status = IddCxDeviceInitialize(device);
    UmcLogW(L"[EvtDeviceAdd] IddCxDeviceInitialize status=0x%08X", status);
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

    UmcLogW(L"[DriverEntry] entered");

    WDF_DRIVER_CONFIG_INIT(&driverConfig, EvtDeviceAdd);

    WDF_OBJECT_ATTRIBUTES_INIT(&driverAttrs);

    status = WdfDriverCreate(
        DriverObject,
        RegistryPath,
        &driverAttrs,
        &driverConfig,
        NULL
    );

    UmcLogW(L"[DriverEntry] WdfDriverCreate status=0x%08X", status);

    return status;
}