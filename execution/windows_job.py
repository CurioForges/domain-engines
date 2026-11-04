"""Windows worker lifetime ownership; closing the job reaps the complete tree."""
import ctypes
from ctypes import wintypes


class _Limits(ctypes.Structure):
    _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
        ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t),
        ('max_working_set', ctypes.c_size_t), ('active_processes', wintypes.DWORD),
        ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]


class _Io(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        'read_operations', 'write_operations', 'other_operations', 'read_bytes', 'write_bytes', 'other_bytes')]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [('basic', _Limits), ('io', _Io), ('process_memory', ctypes.c_size_t),
        ('job_memory', ctypes.c_size_t), ('peak_process_memory', ctypes.c_size_t),
        ('peak_job_memory', ctypes.c_size_t)]


class WindowsJob:
    def __init__(self, pid):
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'CreateJobObjectW': ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            'SetInformationJobObject': ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
            'OpenProcess': ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            'AssignProcessToJobObject': ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            'IsProcessInJob': ([wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)], wintypes.BOOL),
            'CloseHandle': ([wintypes.HANDLE], wintypes.BOOL),
            'WaitForSingleObject': ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            'GetExitCodeProcess': ([wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
        }
        for name, (args, result) in signatures.items():
            getattr(self.api, name).argtypes = args
            getattr(self.api, name).restype = result
        self.process_handle = None
        self._exit_code = None
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = _ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            self.assign(pid)
        except BaseException:
            self.close()
            raise

    def assign(self, pid):
        process = self.api.OpenProcess(0x101101, False, pid)  # Also SYNCHRONIZE: observe the actual interpreter.
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            already_owned = wintypes.BOOL()
            if not self.api.IsProcessInJob(process, self.handle, ctypes.byref(already_owned)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not already_owned.value and not self.api.AssignProcessToJobObject(self.handle, process):
                raise ctypes.WinError(ctypes.get_last_error())
            self.process_handle, process = process, None
        finally:
            if process:
                self.api.CloseHandle(process)

    def exit_code(self):
        if self.process_handle:
            state = self.api.WaitForSingleObject(self.process_handle, 0)
            if state == 258:  # WAIT_TIMEOUT, still alive (even if its eventual exit code is 259).
                return None
            if state != 0:
                raise ctypes.WinError(ctypes.get_last_error())
            code = wintypes.DWORD()
            if not self.api.GetExitCodeProcess(self.process_handle, ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            self._exit_code = code.value
        return self._exit_code

    def wait_exit(self, seconds):
        if self.process_handle and self.api.WaitForSingleObject(self.process_handle, int(seconds * 1000)) != 0:
            raise RuntimeError('Windows Worker 回收未确认进程退出')
        return self.exit_code()

    def close(self):
        try:
            if self.handle:
                handle, self.handle = self.handle, None
                if not self.api.CloseHandle(handle):
                    raise ctypes.WinError(ctypes.get_last_error())
            if self.process_handle:
                self.wait_exit(10)
        finally:
            if self.process_handle:
                process, self.process_handle = self.process_handle, None
                self.api.CloseHandle(process)
