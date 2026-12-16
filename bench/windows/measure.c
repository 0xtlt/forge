// Build with MinGW gcc -O2 -municode measure.c -o measure.exe.
// Invoke with the absolute executable path followed by its normal arguments.
#define _WIN32_WINNT 0x0601
#include <windows.h>
#include <stdio.h>
#include <wchar.h>

static int fail(const char *operation) {
    fprintf(stderr, "%s failed (Win32 %lu)\n", operation, GetLastError());
    return 1;
}

int wmain(int argc, wchar_t **argv) {
    if (argc < 2) return 1;
    // Python's list2cmdline quotes argv[0] iff it contains whitespace.
    // Forward the remaining command line verbatim, preserving argument quoting.
    wchar_t *cmd = GetCommandLineW();
    if (*cmd == L'"') {
        cmd = wcschr(cmd + 1, L'"');
        if (!cmd) return 1;
        ++cmd;
    } else {
        cmd += wcscspn(cmd, L" \t");
    }
    cmd += wcsspn(cmd, L" \t");

    HANDLE job = CreateJobObjectW(NULL, NULL);
    if (!job) return fail("CreateJobObjectW");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {0};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
        return fail("SetInformationJobObject");

    STARTUPINFOW startup = {0};
    PROCESS_INFORMATION child = {0};
    LARGE_INTEGER frequency, start, end;
    startup.cb = sizeof(startup);
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&start);
    if (!CreateProcessW(argv[1], cmd, NULL, NULL, TRUE, CREATE_SUSPENDED,
                        NULL, NULL, &startup, &child))
        return fail("CreateProcessW");
    // Assign before the first instruction so even short-lived children count.
    if (!AssignProcessToJobObject(job, child.hProcess)) {
        int error = fail("AssignProcessToJobObject");
        TerminateProcess(child.hProcess, 1);
        return error;
    }
    if (ResumeThread(child.hThread) == (DWORD)-1) return fail("ResumeThread");
    CloseHandle(child.hThread);
    if (WaitForSingleObject(child.hProcess, INFINITE) != WAIT_OBJECT_0)
        return fail("WaitForSingleObject");

    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION account;
    do {
        if (!QueryInformationJobObject(job, JobObjectBasicAccountingInformation,
                                       &account, sizeof(account), NULL))
            return fail("QueryInformationJobObject");
        if (account.ActiveProcesses) Sleep(1);
    } while (account.ActiveProcesses);
    QueryPerformanceCounter(&end);
    ULONG64 cycles;
    DWORD status;
    if (!GetExitCodeProcess(child.hProcess, &status)) return fail("GetExitCodeProcess");
    if (!QueryProcessCycleTime(child.hProcess, &cycles)) return fail("QueryProcessCycleTime");
    CloseHandle(child.hProcess);
    CloseHandle(job);
    fprintf(stderr, "\nFORGE_MEASURE %.9f %.7f %llu\n",
            (double)(end.QuadPart - start.QuadPart) / frequency.QuadPart,
            (account.TotalUserTime.QuadPart + account.TotalKernelTime.QuadPart) / 1e7,
            (unsigned long long)cycles);
    return (int)status;
}
