/*
 * Stub para DbgPrintEx — o WdfDriverStubUm.lib referencia este simbolo.
 * Definido aqui sem incluir WudfWdm.h para evitar conflito de declaracao.
 * Usa OutputDebugStringW como o usuario pediu — sem ligar ntdll.
 */

#include <windows.h>
#include <stdio.h>
#include <stdarg.h>

/* Assinatura exacta que o WDF espera:
   DWORD DbgPrintEx(DWORD_PTR ComponentId, DWORD Level, PCCH Format, ...)
   O stub chama OutputDebugStringW com a formatacao basica. */

extern "C" ULONG __cdecl DbgPrintEx(
    ULONG ComponentId,
    ULONG Level,
    const char *Format,
    ...
)
{
    UNREFERENCED_PARAMETER(ComponentId);
    UNREFERENCED_PARAMETER(Level);

    if (Format) {
        char buf[512];
        va_list args;
        va_start(args, Format);
        _vsnprintf(buf, sizeof(buf) - 1, Format, args);
        va_end(args);
        buf[sizeof(buf) - 1] = '\0';

        wchar_t wbuf[512];
        int wlen = MultiByteToWideChar(CP_ACP, 0, buf, -1, wbuf, 512);
        if (wlen > 0) {
            OutputDebugStringW(wbuf);
            OutputDebugStringW(L"\n");
        }
    }

    return 0;
}

/* Assinatura exacta do WudfWdm.h: ULONG __cdecl DbgPrintEx(ULONG,ULONG,PCSTR,...) */