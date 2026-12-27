"""Zero-copy native Win32 D3D11/DXGI pop-up viewport with native hair toolbar & CUDA interop."""

import ctypes
import ctypes.wintypes as wt
import threading
import time

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
d3d11 = ctypes.WinDLL("d3d11", use_last_error=True)
nvcuda = ctypes.WinDLL("nvcuda", use_last_error=True)
comctl32 = ctypes.WinDLL("comctl32", use_last_error=True)
try:
    comctl32.InitCommonControls()
except Exception:
    pass

WS_OVERLAPPEDWINDOW = 0x00CF0000
WS_CHILD = 0x40000000
WS_CLIPSIBLINGS = 0x04000000
WS_CLIPCHILDREN = 0x02000000
WS_VISIBLE = 0x10000000
WS_EX_TOPMOST = 0x00000008
BS_PUSHBUTTON = 0x00000000
BS_CHECKBOX = 0x00000002
BS_PUSHLIKE = 0x00001000
BM_SETCHECK = 0x00F1
BST_UNCHECKED = 0
BST_CHECKED = 1
DEFAULT_GUI_FONT = 17
CW_USEDEFAULT = -2147483648
WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_SIZE = 0x0005
WM_SETFONT = 0x0030
WM_COMMAND = 0x0111
WM_HSCROLL = 0x0114
TBM_GETPOS = 0x0400
TBM_SETPOS = 0x0405
TBM_SETRANGE = 0x0406
WM_KEYDOWN = 0x0100
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_MOUSEWHEEL = 0x020A
WM_APP_PRESENT = 0x8001
WM_APP_PROGRESS = 0x8002
SW_HIDE = 0
SW_SHOW = 5
PBS_MARQUEE = 0x08
PBM_SETMARQUEE = 0x040A
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12

TOOLBAR_H = 38
CLOTH_TOOLBAR_ROW_H = 30
CLOTH_TOOLBAR_H = 3 * CLOTH_TOOLBAR_ROW_H + 6

DXGI_FORMAT_R8G8B8A8_UNORM = 28
DXGI_USAGE_RENDER_TARGET_OUTPUT = 0x20
DXGI_SWAP_EFFECT_FLIP_DISCARD = 4
DXGI_SWAP_EFFECT_DISCARD = 0
D3D_DRIVER_TYPE_HARDWARE = 1
D3D11_SDK_VERSION = 7
D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
D3D11_USAGE_DEFAULT = 0
D3D11_BIND_SHADER_RESOURCE = 0x8

CU_MEMORYTYPE_DEVICE = 2
CU_MEMORYTYPE_ARRAY = 3

WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

TOOLBAR_ITEMS = [
    ("tool:comb", "Comb", True, 44),
    ("tool:surfaceComb", "Surf", True, 40),
    ("tool:grab", "Grab", True, 40),
    ("tool:smooth", "Smooth", True, 50),
    ("tool:clump", "Clump", True, 46),
    ("tool:part", "Part", True, 36),
    ("tool:puff", "Puff", True, 36),
    ("tool:lengthen", "Len+", True, 40),
    ("tool:shorten", "Len-", True, 38),
    ("tool:cut", "Cut", True, 34),
    ("tool:drawLock", "Draw", True, 40),
    ("tool:add", "Add", True, 36),
    ("tool:delete", "Del", True, 34),
    ("tool:pin", "Pin", True, 32),
    ("tool:unpin", "Unpin", True, 42),
    ("tool:physics", "Phys", True, 38),
    ("action:smoothAll", "SmoothAll", False, 64),
    ("action:undo", "Undo", False, 42),
    ("toggle:previewHairFx", "Preview FX", True, 76),
    ("toggle:livePhysics", "LivePhys", True, 58),
    ("toggle:showPins", "Pins", True, 38),
    ("action:radiusDown", "Rad-", False, 38),
    ("action:radiusUp", "Rad+", False, 38),
    ("action:strengthDown", "Str-", False, 36),
    ("action:strengthUp", "Str+", False, 36),
    ("toggle:realtime", "RT/PT", True, 46),
    ("action:frame", "Frame", False, 46),
    ("action:done", "Done", False, 44),
]

CLOTH_TOOLBAR_ITEMS = [
    # Row 0: Navigation, Cloth, Sculpt & Anatomy brushes
    ("tool:orbit", "Nav", True, 44, 0),
    ("tool:pull", "Pull", True, 44, 0),
    ("tool:clothDrag", "CDrag", True, 52, 0),
    ("tool:clothRelax", "CRelax", True, 56, 0),
    ("tool:clothInflate", "CPush", True, 52, 0),
    ("tool:grab", "Grab", True, 46, 0),
    ("tool:smooth", "Smooth", True, 58, 0),
    ("tool:inflate", "Inflate", True, 54, 0),
    ("tool:muscle", "Muscle", True, 58, 0),
    ("tool:fat", "Fat", True, 40, 0),
    ("tool:bone", "Bone", True, 48, 0),
    ("tool:cartilage", "Cartilage", True, 68, 0),
    ("tool:skinStretch", "Skin", True, 44, 0),
    ("toggle:dotScale", "Scale", True, 48, 0),
    ("action:dotFacePreset", "FaceDots", False, 66, 0),
    ("action:dotClear", "ClrDots", False, 58, 0),
    ("toggle:dotAnatLock", "AnatLock", True, 68, 0),
    # Row 1: Finishing brushes & stroke controls
    ("tool:pinch", "Pinch", True, 48, 1),
    ("tool:flatten", "Flat", True, 44, 1),
    ("tool:mask", "Mask", True, 48, 1),
    ("tool:unmask", "Unmask", True, 58, 1),
    ("toggle:mirror", "Mirror", True, 54, 1),
    ("toggle:invert", "Inv", True, 38, 1),
    ("toggle:showMask", "Masks", True, 52, 1),
    ("toggle:showEcorcheBone", "vBone", True, 50, 1),
    ("toggle:showEcorcheMuscle", "vMusc", True, 50, 1),
    ("toggle:showEcorcheFat", "vFat", True, 40, 1),
    ("toggle:showEcorcheCart", "vCart", True, 44, 1),
    ("toggle:showEcorcheSkin", "vSkin", True, 48, 1),
    ("action:radiusDown", "Rad-", False, 44, 1),
    ("action:radiusUp", "Rad+", False, 44, 1),
    ("action:strengthDown", "Str-", False, 42, 1),
    ("action:strengthUp", "Str+", False, 42, 1),
    ("action:undo", "Undo", False, 48, 1),
    # Row 2: Live Physics, Timeline Sim, Playback & Viewport controls
    ("toggle:livePhysics", "ClothPhys", True, 72, 2),
    ("toggle:anatomyPhysics", "AnatomyPhys", True, 92, 2),
    ("action:anatomyPrepare", "Fit", False, 46, 2),
    ("action:anatomyReset", "AnatRst", False, 62, 2),
    ("toggle:simRunning", "Sim", True, 44, 2),
    ("action:stepFrame", "Sim+1", False, 52, 2),
    ("action:resetSim", "Reset", False, 50, 2),
    ("action:jumpStart", "|<", False, 30, 2),
    ("action:prevFrame", "<", False, 28, 2),
    ("toggle:playing", "Play", True, 46, 2),
    ("action:nextFrame", ">", False, 28, 2),
    ("toggle:playLoop", "Loop", True, 46, 2),
    ("toggle:realtime", "RT/PT", True, 52, 2),
    ("action:frame", "Frame", False, 52, 2),
    ("action:done", "Done", False, 48, 2),
]


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s):
        import uuid
        u = uuid.UUID(s)
        d4 = (ctypes.c_ubyte * 8)(*u.bytes[8:])
        return cls(u.time_low, u.time_mid, u.time_hi_version, d4)


IID_ID3D11Texture2D = GUID.from_str("{6f15aaf2-d208-4e89-9ab4-489535d34f9c}")


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.UINT),
        ("style", wt.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wt.HINSTANCE),
        ("hIcon", wt.HICON),
        ("hCursor", wt.HANDLE),
        ("hbrBackground", wt.HBRUSH),
        ("lpszMenuName", wt.LPCWSTR),
        ("lpszClassName", wt.LPCWSTR),
        ("hIconSm", wt.HICON),
    ]


class DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [("Count", wt.UINT), ("Quality", wt.UINT)]


class DXGI_MODE_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", wt.UINT),
        ("Height", wt.UINT),
        ("RefreshRate_Num", wt.UINT),
        ("RefreshRate_Den", wt.UINT),
        ("Format", wt.UINT),
        ("ScanlineOrdering", wt.UINT),
        ("Scaling", wt.UINT),
    ]


class DXGI_SWAP_CHAIN_DESC(ctypes.Structure):
    _fields_ = [
        ("BufferDesc", DXGI_MODE_DESC),
        ("SampleDesc", DXGI_SAMPLE_DESC),
        ("BufferUsage", wt.UINT),
        ("BufferCount", wt.UINT),
        ("OutputWindow", wt.HWND),
        ("Windowed", wt.BOOL),
        ("SwapEffect", wt.UINT),
        ("Flags", wt.UINT),
    ]


class D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", wt.UINT),
        ("Height", wt.UINT),
        ("MipLevels", wt.UINT),
        ("ArraySize", wt.UINT),
        ("Format", wt.UINT),
        ("SampleDesc", DXGI_SAMPLE_DESC),
        ("Usage", wt.UINT),
        ("BindFlags", wt.UINT),
        ("CPUAccessFlags", wt.UINT),
        ("MiscFlags", wt.UINT),
    ]


class D3D11_BOX(ctypes.Structure):
    _fields_ = [
        ("left", wt.UINT),
        ("top", wt.UINT),
        ("front", wt.UINT),
        ("right", wt.UINT),
        ("bottom", wt.UINT),
        ("back", wt.UINT),
    ]


class CUDA_MEMCPY2D(ctypes.Structure):
    _fields_ = [
        ("srcXInBytes", ctypes.c_size_t),
        ("srcY", ctypes.c_size_t),
        ("srcMemoryType", ctypes.c_int),
        ("srcHost", ctypes.c_void_p),
        ("srcDevice", ctypes.c_void_p),
        ("srcArray", ctypes.c_void_p),
        ("srcPitch", ctypes.c_size_t),
        ("dstXInBytes", ctypes.c_size_t),
        ("dstY", ctypes.c_size_t),
        ("dstMemoryType", ctypes.c_int),
        ("dstHost", ctypes.c_void_p),
        ("dstDevice", ctypes.c_void_p),
        ("dstArray", ctypes.c_void_p),
        ("dstPitch", ctypes.c_size_t),
        ("WidthInBytes", ctypes.c_size_t),
        ("Height", ctypes.c_size_t),
    ]


user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.CreateWindowExW.argtypes = [
    wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
]
user32.CreateWindowExW.restype = wt.HWND
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wt.ATOM
user32.UnregisterClassW.argtypes = [wt.LPCWSTR, wt.HINSTANCE]
user32.UnregisterClassW.restype = wt.BOOL
user32.LoadCursorW.argtypes = [wt.HINSTANCE, wt.LPCWSTR]
user32.LoadCursorW.restype = wt.HANDLE
user32.GetFocus.restype = wt.HWND
user32.EnableWindow.argtypes = [wt.HWND, wt.BOOL]
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.ShowWindow.restype = wt.BOOL
user32.UpdateWindow.argtypes = [wt.HWND]
user32.UpdateWindow.restype = wt.BOOL
user32.DestroyWindow.argtypes = [wt.HWND]
user32.DestroyWindow.restype = wt.BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
user32.GetMessageW.restype = wt.BOOL
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.PostMessageW.restype = wt.BOOL
user32.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.SendMessageW.restype = ctypes.c_ssize_t
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
user32.SetWindowPos.restype = wt.BOOL
user32.SetFocus.argtypes = [wt.HWND]
user32.SetFocus.restype = wt.HWND
user32.SetCapture.argtypes = [wt.HWND]
user32.SetCapture.restype = wt.HWND
user32.ReleaseCapture.argtypes = []
user32.ReleaseCapture.restype = wt.BOOL
user32.GetKeyState.argtypes = [ctypes.c_int]
user32.GetKeyState.restype = ctypes.c_short
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetClientRect.restype = wt.BOOL
user32.ScreenToClient.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.ScreenToClient.restype = wt.BOOL
user32.SetWindowTextW.argtypes = [wt.HWND, wt.LPCWSTR]
user32.SetWindowTextW.restype = wt.BOOL
gdi32.GetStockObject.argtypes = [ctypes.c_int]
gdi32.GetStockObject.restype = wt.HGDIOBJ
gdi32.CreateSolidBrush.argtypes = [wt.COLORREF]
gdi32.CreateSolidBrush.restype = wt.HBRUSH
kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
kernel32.GetModuleHandleW.restype = wt.HMODULE

nvcuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
nvcuda.cuCtxGetCurrent.restype = ctypes.c_int
nvcuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
nvcuda.cuCtxSetCurrent.restype = ctypes.c_int
nvcuda.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), wt.UINT]
nvcuda.cuEventCreate.restype = ctypes.c_int
nvcuda.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
nvcuda.cuEventDestroy_v2.restype = ctypes.c_int
nvcuda.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
nvcuda.cuEventRecord.restype = ctypes.c_int
nvcuda.cuStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
nvcuda.cuStreamWaitEvent.restype = ctypes.c_int
nvcuda.cuGraphicsD3D11RegisterResource.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, wt.UINT]
nvcuda.cuGraphicsD3D11RegisterResource.restype = ctypes.c_int
nvcuda.cuGraphicsMapResources.argtypes = [wt.UINT, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
nvcuda.cuGraphicsMapResources.restype = ctypes.c_int
nvcuda.cuGraphicsSubResourceGetMappedArray.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, wt.UINT, wt.UINT]
nvcuda.cuGraphicsSubResourceGetMappedArray.restype = ctypes.c_int
nvcuda.cuMemcpy2DAsync_v2.argtypes = [ctypes.POINTER(CUDA_MEMCPY2D), ctypes.c_void_p]
nvcuda.cuMemcpy2DAsync_v2.restype = ctypes.c_int
nvcuda.cuGraphicsUnmapResources.argtypes = [wt.UINT, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
nvcuda.cuGraphicsUnmapResources.restype = ctypes.c_int
nvcuda.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
nvcuda.cuGraphicsUnregisterResource.restype = ctypes.c_int

d3d11.D3D11CreateDeviceAndSwapChain.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wt.UINT,
    ctypes.c_void_p, wt.UINT, wt.UINT,
    ctypes.POINTER(DXGI_SWAP_CHAIN_DESC),
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(wt.UINT),
    ctypes.POINTER(ctypes.c_void_p),
]
d3d11.D3D11CreateDeviceAndSwapChain.restype = ctypes.c_long


def _com_call(ptr, slot, restype, argtypes, *args):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    fn = fn_type(vtbl[slot])
    return fn(ptr, *args)


def _com_release(ptr):
    if ptr:
        _com_call(ptr, 2, wt.ULONG, [])


def _check_cu(res, label):
    if res != 0:
        raise RuntimeError(f"CUDA interop {label} failed with error code {res}")


class NativeCudaViewport:
    """Standalone Win32 D3D11/DXGI pop-up window with native hair toolbar & zero-copy CUDA presentation."""

    def __init__(self, title="Sublayer Hair Grooming & Live Physics", on_input=None, mode="hair"):
        self.title = title
        self.on_input = on_input
        self.mode = mode if mode in ("hair", "cloth") else "hair"
        self._toolbar_items = CLOTH_TOOLBAR_ITEMS if self.mode == "cloth" else TOOLBAR_ITEMS
        self._toolbar_h = CLOTH_TOOLBAR_H if self.mode == "cloth" else TOOLBAR_H + 34
        self._hwnd = None
        self._canvas_hwnd = None
        self._status_hwnd = None
        self._btn_hwnds = {}
        self._active_tool = "orbit" if self.mode == "cloth" else "comb"
        self._toggles = (
            {
                "livePhysics": False,
                "simRunning": False,
                "playing": False,
                "playLoop": True,
                "invert": False,
                "mirror": False,
                "showMask": False,
                "showEcorcheBone": False,
                "showEcorcheMuscle": False,
                "showEcorcheFat": False,
                "showEcorcheCart": False,
                "showEcorcheSkin": True,
                "dotScale": False,
                "dotAnatLock": True,
                "realtime": True,
            }
            if self.mode == "cloth"
            else {"livePhysics": False, "showPins": False, "realtime": True}
        )
        self._pending_toggles = None
        self._pending_tool = None
        self._canvas_size = (1180, 760)
        self._last_move_emit = 0.0
        self._last_hover_norm = (0.5, 0.5)
        self._thread = None
        self._ready = threading.Event()
        self._closed = True
        self._open_error = None
        self._device = None
        self._context = None
        self._swapchain = None
        self._tex = None
        self._cu_resource = None
        self._cu_ctx = None
        self._cu_event = None
        self._tex_w = 0
        self._tex_h = 0
        self._pending_resize = None
        self._pending_frame = None
        self._pending_status = None
        self._last_status_text = ""
        self._prog_hwnd = None
        self._busy_active = False
        self._busy_text = None
        self._present_done = threading.Event()
        self._present_error = None
        self._wndproc_ref = None
        self._canvas_wndproc_ref = None
        self._bg_brush = None

    def is_open(self):
        return (not self._closed) and (self._hwnd is not None)

    def parent_hwnd(self):
        return 0

    def canvas_size(self):
        return self._canvas_size

    def last_hover_norm(self):
        return self._last_hover_norm

    def set_status(self, text):
        self._pending_status = str(text)

    def set_busy(self, busy, text=None):
        self._busy_active = bool(busy)
        self._busy_text = str(text) if (busy and text) else None
        if self._hwnd and not self._closed:
            user32.PostMessageW(self._hwnd, WM_APP_PROGRESS, 0, 0)

    def _layout_status_and_progress(self, nw=None):
        if self.mode != "cloth" or not self._status_hwnd:
            return
        if nw is None:
            nw = self._canvas_size[0]
        sx = getattr(self, "_cloth_status_x", 480)
        sy = getattr(self, "_cloth_status_y", 68)
        if self._prog_hwnd and self._busy_active:
            pw = 136
            user32.SetWindowPos(self._prog_hwnd, None, sx, sy + 1, pw, 18, SWP_NOZORDER | SWP_NOACTIVATE)
            user32.ShowWindow(self._prog_hwnd, SW_SHOW)
            user32.SendMessageW(self._prog_hwnd, PBM_SETMARQUEE, 1, 30)
            st_x = sx + pw + 8
            st_w = max(80, nw - st_x - 6)
            user32.SetWindowPos(self._status_hwnd, None, st_x, sy, st_w, 20, SWP_NOZORDER | SWP_NOACTIVATE)
        else:
            if self._prog_hwnd:
                user32.SendMessageW(self._prog_hwnd, PBM_SETMARQUEE, 0, 0)
                user32.ShowWindow(self._prog_hwnd, SW_HIDE)
            st_w = max(120, nw - sx - 6)
            user32.SetWindowPos(self._status_hwnd, None, sx, sy, st_w, 20, SWP_NOZORDER | SWP_NOACTIVATE)

    def _apply_busy_ui(self, busy, text=None):
        self._busy_active = bool(busy)
        self._busy_text = str(text) if (busy and text) else None
        self._layout_status_and_progress()
        if self._status_hwnd:
            if self._busy_active and self._busy_text:
                user32.SetWindowTextW(self._status_hwnd, self._busy_text)
            elif not self._busy_active and self._last_status_text:
                user32.SetWindowTextW(self._status_hwnd, self._last_status_text)
        if self._hwnd:
            user32.UpdateWindow(self._hwnd)

    def set_toggles(self, toggles):
        if isinstance(toggles, dict):
            self._pending_toggles = {str(k): bool(v) for k, v in toggles.items()}

    def set_active_tool(self, tool_name):
        if isinstance(tool_name, str) and tool_name:
            self._pending_tool = tool_name

    def set_rect(self, x, y, width, height):
        pass

    def open(self, width=1180, height=760, parent_hwnd=0, x=0, y=0):
        width = max(640, int(width))
        height = max(480, int(height))
        if self.is_open():
            return
        cu_ctx = ctypes.c_void_p()
        _check_cu(nvcuda.cuCtxGetCurrent(ctypes.byref(cu_ctx)), "cuCtxGetCurrent")
        if not cu_ctx.value:
            raise RuntimeError("No active CUDA context when opening native viewport")
        self._cu_ctx = cu_ctx.value
        ev = ctypes.c_void_p()
        _check_cu(nvcuda.cuEventCreate(ctypes.byref(ev), 2), "cuEventCreate")
        self._cu_event = ev.value

        self._closed = False
        self._open_error = None
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._window_loop, args=(width, height), daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)
        if self._open_error is not None:
            raise self._open_error

    def _window_loop(self, width, height):
        hinst = kernel32.GetModuleHandleW(None)
        cls_name = f"OrchFlowNativeHairWin_{id(self)}"
        canvas_cls = f"OrchFlowNativeHairCanvas_{id(self)}"
        try:
            self._window_loop_inner(hinst, cls_name, canvas_cls, width, height)
        except Exception as exc:
            import sys, traceback
            traceback.print_exc(file=sys.stderr)
            self._open_error = exc
            self._closed = True
            self._ready.set()

    def _sync_button_states(self):
        label = getattr(self, "_amt_label_hwnd", None)
        if label and self.mode == "cloth":
            user32.SetWindowTextW(label, "%" if self._active_tool in ("fat", "muscle") else "Amt")
        for idx, item in enumerate(self._toolbar_items, start=100):
            cmd_id, _, is_toggle = item[0], item[1], item[2]
            bh = self._btn_hwnds.get(idx)
            if bh and self.mode == "hair":
                if cmd_id == "toggle:previewHairFx":
                    user32.EnableWindow(bh, self._toggles.get("hasHairFx", False))
            if not bh or not is_toggle:
                continue
            if cmd_id.startswith("tool:"):
                checked = (cmd_id.split(":", 1)[1] == self._active_tool)
            elif cmd_id.startswith("toggle:"):
                checked = bool(self._toggles.get(cmd_id.split(":", 1)[1], False))
            else:
                checked = False
            user32.SendMessageW(bh, BM_SETCHECK, BST_CHECKED if checked else BST_UNCHECKED, 0)

    def _window_loop_inner(self, hinst, cls_name, canvas_cls, width, height):
        _check_cu(nvcuda.cuCtxSetCurrent(self._cu_ctx), "cuCtxSetCurrent")
        self._bg_brush = gdi32.CreateSolidBrush(0x001E1915)

        def _main_wnd_proc(hwnd, msg, wp, lp):
            try:
                return _main_wnd_proc_impl(hwnd, msg, wp, lp)
            except Exception:
                import sys, traceback
                traceback.print_exc(file=sys.stderr)
                return user32.DefWindowProcW(hwnd, msg, wp, lp)

        def _main_wnd_proc_impl(hwnd, msg, wp, lp):
            if msg == WM_CLOSE:
                self._closed = True
                self._present_done.set()
                if self.on_input is not None:
                    self.on_input({"type": "toolbar", "action": "closed"})
                user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                self._closed = True
                self._hwnd = None
                self._canvas_hwnd = None
                self._present_done.set()
                user32.PostQuitMessage(0)
                return 0
            if msg == WM_SIZE:
                nw = max(64, lp & 0xFFFF)
                nh = max(64, (lp >> 16) & 0xFFFF)
                ch = max(64, nh - self._toolbar_h)
                self._canvas_size = (nw, ch)
                if self._canvas_hwnd:
                    user32.SetWindowPos(self._canvas_hwnd, None, 0, self._toolbar_h, nw, ch, SWP_NOZORDER | SWP_NOACTIVATE)
                if self._status_hwnd:
                    if self.mode == "cloth":
                        self._layout_status_and_progress(nw)
                    else:
                        sw = 244
                        sx = max(6, nw - sw - 6)
                        user32.SetWindowPos(self._status_hwnd, None, sx, 9, sw, TOOLBAR_H - 16, SWP_NOZORDER | SWP_NOACTIVATE)
                if self.on_input is not None:
                    self.on_input({"type": "resize", "width": nw, "height": ch})
                return 0
            if msg == WM_APP_PROGRESS:
                self._apply_busy_ui(self._busy_active, self._busy_text)
                return 0
            if msg in (WM_KEYDOWN, WM_MOUSEWHEEL) and self.on_input is not None and self._canvas_hwnd:
                self._emit_win32_input(self._canvas_hwnd, msg, wp, lp)
                return 0
            if msg == WM_HSCROLL and getattr(self, "_den_hwnd", None) and int(lp) == int(self._den_hwnd):
                val = max(16, min(300, int(user32.SendMessageW(self._den_hwnd, TBM_GETPOS, 0, 0))))
                if val != getattr(self, "_draw_density", 120):
                    self._draw_density = val
                    if self.on_input is not None:
                        self.on_input({
                            "type": "toolbar",
                            "command": "set:drawDensity",
                            "drawDensity": val,
                        })
                return 0
            if msg == 0x0138:  # WM_CTLCOLORSTATIC: dark toolbar labels with crisp light text
                hdc = wt.HDC(wp)
                gdi32.SetTextColor(hdc, 0x00ECEEF2)
                gdi32.SetBkColor(hdc, 0x001E1A16)
                if not getattr(self, "_dark_bg_brush", None):
                    self._dark_bg_brush = gdi32.CreateSolidBrush(0x001E1A16)
                return self._dark_bg_brush
            if msg == 0x0020 and (int(lp) & 0xFFFF) == 1:  # WM_SETCURSOR in HTCLIENT
                if self._active_tool in ("muscle", "fat", "bone", "cartilage", "skinStretch"):
                    user32.SetCursor(user32.LoadCursorW(None, ctypes.cast(32515, wt.LPCWSTR)))
                    return 1
            if msg == WM_COMMAND:
                ctrl_id = int(wp) & 0xFFFF
                notify_code = (int(wp) >> 16) & 0xFFFF
                if 300 <= ctrl_id <= 306 and not getattr(self, "_syncing_fx", False):
                    if ctrl_id == 300 and notify_code == 1:
                        idx = user32.SendMessageW(self._fx_controls["preset"], 0x0147, 0, 0)
                        if 0 <= idx < 5 and self.on_input:
                            self.on_input({"type":"toolbar","command":"set:hairFx","fxKey":"preset","fxValue":("off","dreads","waves","curls","fill")[idx]})
                    elif ctrl_id > 300 and notify_code == 0x0300:
                        key, lo, hi, integral = self._fx_fields[ctrl_id - 301]
                        control = self._fx_controls.get(key)
                        if control:
                            buf = ctypes.create_unicode_buffer(40)
                            user32.GetWindowTextW(control, buf, 40)
                            try:
                                val = float(buf.value)
                                if lo <= val <= hi and (not integral or val.is_integer()) and self.on_input:
                                    self.on_input({"type":"toolbar","command":"set:hairFx","fxKey":key,"fxValue":int(val) if integral else val})
                            except ValueError:
                                pass
                    return 0
                if ctrl_id == 213:  # Apply All button
                    self._apply_busy_ui(True, "Applying anatomy edit...")
                    payload = {"type": "toolbar", "command": "action:anatomyApplyAll"}
                    ehwnd = getattr(self, "_amt_hwnd", None)
                    if ehwnd:
                        tbuf = ctypes.create_unicode_buffer(32)
                        user32.GetWindowTextW(ehwnd, tbuf, 32)
                        try:
                            fval = float(tbuf.value.strip())
                            if fval >= 0.0:
                                payload["anatomyGlobalAmount"] = min(10000.0, fval)
                        except ValueError:
                            pass
                    if self.on_input is not None:
                        self.on_input(payload)
                    if self._canvas_hwnd:
                        user32.SetFocus(self._canvas_hwnd)
                    return 0
                if ctrl_id in (210, 211, 212, 214, 215, 216) and notify_code == 0x0300:  # EN_CHANGE
                    ctrl_map = {
                        210: "_grav_hwnd",
                        211: "_int_hwnd",
                        212: "_amt_hwnd",
                        214: "_sub_hwnd",
                        215: "_iter_hwnd",
                        216: "_tens_hwnd",
                    }
                    ehwnd = getattr(self, ctrl_map[ctrl_id], None)
                    if ehwnd:
                        tbuf = ctypes.create_unicode_buffer(32)
                        user32.GetWindowTextW(ehwnd, tbuf, 32)
                        try:
                            fval = float(tbuf.value.strip())
                            if ctrl_id == 210 and 0.0 <= fval <= 10.0 and self.on_input is not None:
                                self.on_input({"type": "toolbar", "command": "set:anatomyGravity", "anatomyGravity": fval})
                            elif ctrl_id == 211 and 0.1 <= fval <= 100.0 and self.on_input is not None:
                                self.on_input({"type": "toolbar", "command": "set:anatomyIntensity", "anatomyIntensity": fval})
                            elif ctrl_id == 212 and fval >= 0.0 and self.on_input is not None:
                                self.on_input({"type": "toolbar", "command": "set:anatomyGlobalAmount", "anatomyGlobalAmount": min(10000.0, fval)})
                            elif ctrl_id == 214 and 1 <= int(fval) <= 32 and self.on_input is not None:
                                self.on_input({"type": "toolbar", "command": "set:simSubsteps", "simSubsteps": int(fval)})
                            elif ctrl_id == 215 and 1 <= int(fval) <= 32 and self.on_input is not None:
                                self.on_input({"type": "toolbar", "command": "set:simIterations", "simIterations": int(fval)})
                            elif ctrl_id == 216 and 0.1 <= fval <= 10.0 and self.on_input is not None:
                                self.on_input({"type": "toolbar", "command": "set:skinTension", "skinTension": fval})
                        except ValueError:
                            pass
                    return 0
                if ctrl_id == 200 and notify_code == 1 and getattr(self, "_vpct_hwnd", None):
                    sel = int(user32.SendMessageW(self._vpct_hwnd, 0x0147, 0, 0))
                    pct = 100 if sel <= 0 else (50 if sel == 1 else 25)
                    self._vertex_pct = pct
                    if self._canvas_hwnd:
                        user32.SetFocus(self._canvas_hwnd)
                    if self.on_input is not None:
                        self.on_input({
                            "type": "toolbar",
                            "command": "set:vertexPct",
                            "vertexPct": pct,
                        })
                    return 0
                if ctrl_id == 201 and notify_code == 1 and getattr(self, "_tip_hwnd", None):
                    sel = int(user32.SendMessageW(self._tip_hwnd, 0x0147, 0, 0))
                    tip_opts = (10, 25, 50, 75, 100)
                    tpct = tip_opts[sel] if 0 <= sel < len(tip_opts) else 25
                    self._draw_tip_pct = tpct
                    if self._canvas_hwnd:
                        user32.SetFocus(self._canvas_hwnd)
                    if self.on_input is not None:
                        self.on_input({
                            "type": "toolbar",
                            "command": "set:drawTipPct",
                            "drawTipPct": tpct,
                        })
                    return 0
                idx = ctrl_id - 100
                if notify_code == 0 and 0 <= idx < len(self._toolbar_items):
                    cmd_id = self._toolbar_items[idx][0]
                    if cmd_id == "action:done":
                        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                        return 0
                    if cmd_id.startswith("tool:"):
                        self._active_tool = cmd_id.split(":", 1)[1]
                    elif cmd_id.startswith("toggle:"):
                        k = cmd_id.split(":", 1)[1]
                        self._toggles[k] = not self._toggles.get(k, False)
                    if cmd_id == "action:anatomyPrepare":
                        self._apply_busy_ui(True, "Fitting anatomy and preparing solver...")
                    elif cmd_id == "toggle:anatomyPhysics":
                        if self._toggles.get("anatomyPhysics"):
                            self._apply_busy_ui(True, "Starting AnatomyPhys...")
                        else:
                            self._apply_busy_ui(False)
                    self._sync_button_states()
                    if self._canvas_hwnd:
                        user32.SetFocus(self._canvas_hwnd)
                    if self.on_input is not None:
                        self.on_input({
                            "type": "toolbar",
                            "command": cmd_id,
                            "tool": self._active_tool,
                            "toggles": dict(self._toggles),
                        })
                return 0
            return user32.DefWindowProcW(hwnd, msg, wp, lp)

        def _canvas_wnd_proc(hwnd, msg, wp, lp):
            try:
                return _canvas_wnd_proc_impl(hwnd, msg, wp, lp)
            except Exception:
                import sys, traceback
                traceback.print_exc(file=sys.stderr)
                return user32.DefWindowProcW(hwnd, msg, wp, lp)

        def _canvas_wnd_proc_impl(hwnd, msg, wp, lp):
            if msg == WM_APP_PRESENT:
                frame = self._pending_frame
                self._pending_frame = None
                if frame is not None:
                    try:
                        self._present_on_window_thread(*frame)
                        self._present_error = None
                    except Exception as exc:
                        self._present_error = exc
                    finally:
                        self._present_done.set()
                return 0
            if msg == WM_SIZE:
                nw = lp & 0xFFFF
                nh = (lp >> 16) & 0xFFFF
                if nw > 16 and nh > 16:
                    self._pending_resize = (nw, nh)
                return 0
            if msg in (
                WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP,
                WM_RBUTTONDOWN, WM_RBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP,
                WM_MOUSEWHEEL, WM_KEYDOWN,
            ) and self.on_input is not None:
                self._emit_win32_input(hwnd, msg, wp, lp)
                if msg in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN):
                    user32.SetFocus(hwnd)
                    user32.SetCapture(hwnd)
                elif msg in (WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP):
                    user32.ReleaseCapture()
                return 0
            return user32.DefWindowProcW(hwnd, msg, wp, lp)

        self._wndproc_ref = WNDPROC(_main_wnd_proc)
        self._canvas_wndproc_ref = WNDPROC(_canvas_wnd_proc)

        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.hCursor = user32.LoadCursorW(None, ctypes.cast(32512, wt.LPCWSTR))
        wc.hbrBackground = self._bg_brush
        wc.lpszClassName = cls_name
        user32.RegisterClassExW(ctypes.byref(wc))

        wc_c = WNDCLASSEXW()
        wc_c.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc_c.lpfnWndProc = self._canvas_wndproc_ref
        wc_c.hInstance = hinst
        wc_c.hCursor = user32.LoadCursorW(None, ctypes.cast(32512, wt.LPCWSTR))
        wc_c.lpszClassName = canvas_cls
        user32.RegisterClassExW(ctypes.byref(wc_c))

        hwnd = user32.CreateWindowExW(
            WS_EX_TOPMOST if self.mode == "cloth" else 0,
            cls_name, self.title, WS_OVERLAPPEDWINDOW | WS_VISIBLE | WS_CLIPCHILDREN,
            CW_USEDEFAULT, CW_USEDEFAULT, width, height + self._toolbar_h,
            None, None, hinst, None,
        )
        if not hwnd:
            self._open_error = RuntimeError("Failed to create Win32 native viewport window")
            self._closed = True
            self._ready.set()
            return
        self._hwnd = hwnd

        # Create toolbar buttons along the top strip with crisp Segoe UI font.
        gui_font = gdi32.CreateFontW(
            -14, 0, 0, 0, 500, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI",
        ) or gdi32.GetStockObject(DEFAULT_GUI_FONT)
        self._ui_font = gui_font
        row_x = {0: 8, 1: 8, 2: 8}
        for idx, item in enumerate(self._toolbar_items, start=100):
            _cmd, label, is_toggle, bw = item[0], item[1], item[2], item[3]
            row = item[4] if len(item) > 4 else 0
            bx = row_x.get(row, 8)
            by = 5 + row * CLOTH_TOOLBAR_ROW_H if self.mode == "cloth" else 6
            bh_px = 27 if self.mode == "cloth" else (TOOLBAR_H - 12)
            bstyle = WS_CHILD | WS_VISIBLE | (BS_CHECKBOX | BS_PUSHLIKE if is_toggle else BS_PUSHBUTTON)
            bh = user32.CreateWindowExW(
                0, "BUTTON", label, bstyle,
                bx, by, bw, bh_px,
                hwnd, ctypes.c_void_p(idx), hinst, None,
            )
            if bh:
                user32.SendMessageW(bh, WM_SETFONT, gui_font, 1)
                self._btn_hwnds[idx] = bh
            row_x[row] = bx + bw + 5
        bx = row_x[0]
        if self.mode == "cloth":
            # Editable Gravity & Intensity numeric boxes on Row 1
            r1x = row_x.get(1, 6) + 4
            r1y = 5 + 1 * CLOTH_TOOLBAR_ROW_H
            glbl = user32.CreateWindowExW(
                0, "STATIC", "Grav", WS_CHILD | WS_VISIBLE,
                r1x, r1y + 5, 28, 18, hwnd, None, hinst, None,
            )
            if glbl:
                user32.SendMessageW(glbl, WM_SETFONT, gui_font, 1)
            self._grav_hwnd = user32.CreateWindowExW(
                0x00000200, "EDIT", "0.65", WS_CHILD | WS_VISIBLE | 0x0080,
                r1x + 30, r1y + 2, 40, 22, hwnd, ctypes.c_void_p(210), hinst, None,
            )
            if self._grav_hwnd:
                user32.SendMessageW(self._grav_hwnd, WM_SETFONT, gui_font, 1)
            ilbl = user32.CreateWindowExW(
                0, "STATIC", "Int", WS_CHILD | WS_VISIBLE,
                r1x + 76, r1y + 5, 20, 18, hwnd, None, hinst, None,
            )
            if ilbl:
                user32.SendMessageW(ilbl, WM_SETFONT, gui_font, 1)
            self._int_hwnd = user32.CreateWindowExW(
                0x00000200, "EDIT", "1.00", WS_CHILD | WS_VISIBLE | 0x0080,
                r1x + 98, r1y + 2, 40, 22, hwnd, ctypes.c_void_p(211), hinst, None,
            )
            if self._int_hwnd:
                user32.SendMessageW(self._int_hwnd, WM_SETFONT, gui_font, 1)
            albl = user32.CreateWindowExW(
                0, "STATIC", "%", WS_CHILD | WS_VISIBLE,
                r1x + 144, r1y + 5, 24, 18, hwnd, None, hinst, None,
            )
            self._amt_label_hwnd = albl
            if albl:
                user32.SendMessageW(albl, WM_SETFONT, gui_font, 1)
            self._amt_hwnd = user32.CreateWindowExW(
                0x00000200, "EDIT", "150", WS_CHILD | WS_VISIBLE | 0x0080,
                r1x + 170, r1y + 2, 40, 22, hwnd, ctypes.c_void_p(212), hinst, None,
            )
            if self._amt_hwnd:
                user32.SendMessageW(self._amt_hwnd, WM_SETFONT, gui_font, 1)
            abtn = user32.CreateWindowExW(
                0, "BUTTON", "Apply All", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                r1x + 214, r1y, 64, 26, hwnd, ctypes.c_void_p(213), hinst, None,
            )
            if abtn:
                user32.SendMessageW(abtn, WM_SETFONT, gui_font, 1)
            # Row 2 sim parameter controls (Substeps, Iterations) right after Done
            r2x = row_x.get(2, 6) + 4
            r2y = 5 + 2 * CLOTH_TOOLBAR_ROW_H
            slbl = user32.CreateWindowExW(
                0, "STATIC", "Sub", WS_CHILD | WS_VISIBLE,
                r2x, r2y + 5, 24, 18, hwnd, None, hinst, None,
            )
            if slbl:
                user32.SendMessageW(slbl, WM_SETFONT, gui_font, 1)
            self._sub_hwnd = user32.CreateWindowExW(
                0x00000200, "EDIT", "10", WS_CHILD | WS_VISIBLE | 0x0080,
                r2x + 26, r2y + 2, 32, 22, hwnd, ctypes.c_void_p(214), hinst, None,
            )
            if self._sub_hwnd:
                user32.SendMessageW(self._sub_hwnd, WM_SETFONT, gui_font, 1)
            itlbl = user32.CreateWindowExW(
                0, "STATIC", "Iter", WS_CHILD | WS_VISIBLE,
                r2x + 62, r2y + 5, 22, 18, hwnd, None, hinst, None,
            )
            if itlbl:
                user32.SendMessageW(itlbl, WM_SETFONT, gui_font, 1)
            self._iter_hwnd = user32.CreateWindowExW(
                0x00000200, "EDIT", "8", WS_CHILD | WS_VISIBLE | 0x0080,
                r2x + 86, r2y + 2, 32, 22, hwnd, ctypes.c_void_p(215), hinst, None,
            )
            if self._iter_hwnd:
                user32.SendMessageW(self._iter_hwnd, WM_SETFONT, gui_font, 1)
            tlbl = user32.CreateWindowExW(
                0, "STATIC", "Tens", WS_CHILD | WS_VISIBLE,
                r2x + 122, r2y + 5, 28, 18, hwnd, None, hinst, None,
            )
            if tlbl:
                user32.SendMessageW(tlbl, WM_SETFONT, gui_font, 1)
            self._tens_hwnd = user32.CreateWindowExW(
                0x00000200, "EDIT", "1.0", WS_CHILD | WS_VISIBLE | 0x0080,
                r2x + 152, r2y + 2, 36, 22, hwnd, ctypes.c_void_p(216), hinst, None,
            )
            if self._tens_hwnd:
                user32.SendMessageW(self._tens_hwnd, WM_SETFONT, gui_font, 1)
            # Subclass all 6 numerical EDIT boxes for vertical mouse-drag scrubbing
            # (click-and-drag up/down adjusts value live; normal click still types)
            self._num_scrub_procs = []
            self._num_scrub_state = {}
            user32.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_void_p]
            user32.SetWindowLongPtrW.restype = ctypes.c_void_p
            user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
            user32.CallWindowProcW.restype = ctypes.c_ssize_t
            _scrub_specs = [
                (self._grav_hwnd, 0.02, 0.0, 10.0, False),
                (self._int_hwnd, 0.25, 0.1, 100.0, False),
                (self._amt_hwnd, 1.0, 0.0, 10000.0, False),
                (self._sub_hwnd, 0.25, 1.0, 32.0, True),
                (self._iter_hwnd, 0.25, 1.0, 32.0, True),
                (self._tens_hwnd, 0.05, 0.1, 10.0, False),
            ]
            for e_hwnd, step_v, vmin, vmax, is_int in _scrub_specs:
                if not e_hwnd:
                    continue
                key = int(e_hwnd)
                self._num_scrub_state[key] = {"down": False, "drag": False, "y0": 0, "v0": vmin, "orig": None}

                def _make_scrub_proc(k, step_val, lo, hi, as_int):
                    def _proc(ch, msg, wp, lp):
                        st = self._num_scrub_state.get(k)
                        orig = st.get("orig") if st else None
                        if not orig:
                            return user32.DefWindowProcW(ch, msg, wp, lp)
                        try:
                            if msg == WM_LBUTTONDOWN:
                                y = ctypes.c_short((lp >> 16) & 0xFFFF).value
                                tbuf = ctypes.create_unicode_buffer(32)
                                user32.GetWindowTextW(ch, tbuf, 32)
                                try:
                                    v0 = float(tbuf.value.strip())
                                except ValueError:
                                    v0 = lo
                                st["down"] = True
                                st["drag"] = False
                                st["y0"] = y
                                st["v0"] = v0
                                return user32.CallWindowProcW(orig, ch, msg, wp, lp)
                            if msg == WM_MOUSEMOVE and st["down"] and (int(wp) & 0x0001):
                                y = ctypes.c_short((lp >> 16) & 0xFFFF).value
                                dy = st["y0"] - y
                                if not st["drag"] and abs(dy) >= 4:
                                    st["drag"] = True
                                    user32.SetCapture(ch)
                                if st["drag"]:
                                    user32.SetCursor(user32.LoadCursorW(None, ctypes.cast(32645, wt.LPCWSTR)))
                                    nv = max(lo, min(hi, st["v0"] + dy * step_val))
                                    txt = str(int(round(nv))) if as_int else f"{nv:.2f}"
                                    user32.SetWindowTextW(ch, txt)
                                    return 0
                            if msg == WM_LBUTTONUP and st["down"]:
                                was_drag = st["drag"]
                                st["down"] = False
                                st["drag"] = False
                                if was_drag:
                                    user32.ReleaseCapture()
                                    if self._canvas_hwnd:
                                        user32.SetFocus(self._canvas_hwnd)
                                    return 0
                        except Exception:
                            pass
                        return user32.CallWindowProcW(orig, ch, msg, wp, lp)
                    return WNDPROC(_proc)

                cb = _make_scrub_proc(key, step_v, vmin, vmax, is_int)
                self._num_scrub_procs.append(cb)
                cb_addr = ctypes.cast(cb, ctypes.c_void_p)
                orig_proc = user32.SetWindowLongPtrW(e_hwnd, -4, cb_addr)
                self._num_scrub_state[key]["orig"] = orig_proc
            self._cloth_status_x = r2x + 194
            self._cloth_status_y = 9 + 2 * CLOTH_TOOLBAR_ROW_H
        self._sync_button_states()
        if self.mode != "cloth":
            self._vertex_pct = 100
            self._vpct_hwnd = user32.CreateWindowExW(
                0, "COMBOBOX", "", WS_CHILD | WS_VISIBLE | 0x0003,
                bx + 2, 6, 56, 120,
                hwnd, ctypes.c_void_p(200), hinst, None,
            )
            if self._vpct_hwnd:
                user32.SendMessageW(self._vpct_hwnd, WM_SETFONT, gui_font, 1)
                for opt in ("100%", "50%", "25%"):
                    buf = ctypes.create_unicode_buffer(opt)
                    user32.SendMessageW(self._vpct_hwnd, 0x0143, 0, ctypes.addressof(buf))
                user32.SendMessageW(self._vpct_hwnd, 0x014E, 0, 0)
                bx += 60
            self._draw_tip_pct = 25
            self._tip_hwnd = user32.CreateWindowExW(
                0, "COMBOBOX", "", WS_CHILD | WS_VISIBLE | 0x0003,
                bx + 2, 6, 70, 140,
                hwnd, ctypes.c_void_p(201), hinst, None,
            )
            if self._tip_hwnd:
                user32.SendMessageW(self._tip_hwnd, WM_SETFONT, gui_font, 1)
                for opt in ("Tip 10%", "Tip 25%", "Tip 50%", "Tip 75%", "Tip 100%"):
                    buf = ctypes.create_unicode_buffer(opt)
                    user32.SendMessageW(self._tip_hwnd, 0x0143, 0, ctypes.addressof(buf))
                user32.SendMessageW(self._tip_hwnd, 0x014E, 1, 0)
                bx += 74
            self._draw_density = 120
            self._den_lbl_hwnd = user32.CreateWindowExW(
                0, "STATIC", "Den", WS_CHILD | WS_VISIBLE,
                bx + 2, 9, 24, TOOLBAR_H - 16,
                hwnd, None, hinst, None,
            )
            if self._den_lbl_hwnd:
                user32.SendMessageW(self._den_lbl_hwnd, WM_SETFONT, gui_font, 1)
                bx += 26
            self._den_hwnd = user32.CreateWindowExW(
                0, "msctls_trackbar32", "", WS_CHILD | WS_VISIBLE | 0x0010,
                bx, 6, 86, TOOLBAR_H - 12,
                hwnd, ctypes.c_void_p(202), hinst, None,
            )
            if self._den_hwnd:
                user32.SendMessageW(self._den_hwnd, TBM_SETRANGE, 1, (300 << 16) | 16)
                user32.SendMessageW(self._den_hwnd, TBM_SETPOS, 1, 120)
                bx += 90
            self._fx_controls = {}
            self._fx_fields = [("strandsPerGuide",1,64,True),("guideStep",1,1000,True),
                               ("radius",.00001,1,False),("width",.000001,.1,False),
                               ("turns",0,20,False),("seed",0,4294967295,True)]
            self._fx_controls["preset"] = user32.CreateWindowExW(
                0,"COMBOBOX","",WS_CHILD|WS_VISIBLE|0x0003,8,40,100,150,
                hwnd,ctypes.c_void_p(300),hinst,None)
            for option in ("Off","Dreads","Waves","Curls","Fill"):
                buf = ctypes.create_unicode_buffer(option)
                user32.SendMessageW(self._fx_controls["preset"],0x0143,0,ctypes.addressof(buf))
            user32.SendMessageW(self._fx_controls["preset"],0x014E,0,0)
            x = 116
            for i, ((key, _, _, _), label) in enumerate(zip(self._fx_fields,
                    ("Hairs/guide","Every N","Radius (m)","Width (m)","Turns","Seed"))):
                user32.CreateWindowExW(0,"STATIC",label,WS_CHILD|WS_VISIBLE,x,45,76,20,hwnd,None,hinst,None)
                self._fx_controls[key] = user32.CreateWindowExW(
                    0x200,"EDIT","",WS_CHILD|WS_VISIBLE|0x0080,x+76,40,65,25,
                    hwnd,ctypes.c_void_p(301+i),hinst,None)
                x += 146
            for control in self._fx_controls.values():
                user32.SendMessageW(control,WM_SETFONT,gui_font,1)
        default_status = (
            "Cloth & Sculpt | Space Sim/Pause Ã‚Â· [ ] Radius Ã‚Â· RMB Pan"
            if self.mode == "cloth"
            else "Rad: 0.060 | Str: 1.00 | comb"
        )
        if self.mode == "cloth":
            status_x = self._cloth_status_x
            status_y = self._cloth_status_y
            status_w = max(120, width - status_x - 6)
            status_h = 20
        else:
            status_x = bx + 4
            status_y = 9
            status_w = 240
            status_h = TOOLBAR_H - 16
        self._status_hwnd = user32.CreateWindowExW(
            0, "STATIC", default_status,
            WS_CHILD | WS_VISIBLE,
            status_x, status_y, status_w, status_h,
            hwnd, None, hinst, None,
        )
        if self._status_hwnd:
            user32.SendMessageW(self._status_hwnd, WM_SETFONT, gui_font, 1)
        self._last_status_text = default_status
        if self.mode == "cloth":
            self._prog_hwnd = user32.CreateWindowExW(
                0, "msctls_progress32", "",
                WS_CHILD | PBS_MARQUEE,
                status_x, status_y + 1, 136, 18,
                hwnd, None, hinst, None,
            )

        # Create child D3D11 canvas HWND below toolbar
        crect = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(crect))
        cw = max(64, crect.right - crect.left)
        ch = max(64, crect.bottom - crect.top - self._toolbar_h)
        canvas_hwnd = user32.CreateWindowExW(
            0, canvas_cls, "", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS,
            0, self._toolbar_h, cw, ch,
            hwnd, None, hinst, None,
        )
        if not canvas_hwnd:
            self._open_error = RuntimeError("Failed to create native D3D11 canvas child window")
            self._closed = True
            user32.DestroyWindow(hwnd)
            self._ready.set()
            return
        self._canvas_hwnd = canvas_hwnd
        self._canvas_size = (cw, ch)

        try:
            self._init_d3d11(canvas_hwnd, cw, ch)
        except Exception as exc:
            self._open_error = exc
            self._closed = True
            user32.DestroyWindow(hwnd)
            self._ready.set()
            return

        user32.ShowWindow(hwnd, SW_SHOW)
        user32.UpdateWindow(hwnd)
        self._ready.set()

        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        self._cleanup_d3d11()
        user32.UnregisterClassW(canvas_cls, hinst)
        user32.UnregisterClassW(cls_name, hinst)

    def _emit_win32_input(self, hwnd, msg, wp, lp):
        rect = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        cw = max(1, rect.right - rect.left)
        ch = max(1, rect.bottom - rect.top)
        sx = ctypes.c_short(lp & 0xFFFF).value
        sy = ctypes.c_short((lp >> 16) & 0xFFFF).value
        shift_down = bool(user32.GetKeyState(VK_SHIFT) & 0x8000)
        ctrl_down = bool(user32.GetKeyState(VK_CONTROL) & 0x8000)
        alt_down = bool(user32.GetKeyState(VK_MENU) & 0x8000)
        if msg == WM_KEYDOWN:
            vk = int(wp)
            key = (
                "[" if vk == 0xDB else (
                    "]" if vk == 0xDD else (
                        "Escape" if vk == 0x1B else (
                            " " if vk == 0x20 else ""
                        )
                    )
                )
            )
            if key:
                self.on_input({
                    "type": "keydown", "key": key,
                    "shiftKey": shift_down, "ctrlKey": ctrl_down, "altKey": alt_down,
                })
            return
        if msg == WM_MOUSEWHEEL:
            delta = ctypes.c_short((wp >> 16) & 0xFFFF).value
            pt = wt.POINT(sx, sy)
            user32.ScreenToClient(hwnd, ctypes.byref(pt))
            self.on_input({
                "type": "wheel", "x": int(pt.x), "y": int(pt.y),
                "width": cw, "height": ch, "deltaY": float(-delta),
                "shiftKey": shift_down, "ctrlKey": ctrl_down, "altKey": alt_down,
            })
            return
        kind_map = {
            WM_MOUSEMOVE: ("mousemove", -1),
            WM_LBUTTONDOWN: ("mousedown", 0),
            WM_LBUTTONUP: ("mouseup", 0),
            WM_MBUTTONDOWN: ("mousedown", 1),
            WM_MBUTTONUP: ("mouseup", 1),
            WM_RBUTTONDOWN: ("mousedown", 2),
            WM_RBUTTONUP: ("mouseup", 2),
        }
        kind, btn = kind_map.get(msg, ("", -1))
        if kind:
            self._last_hover_norm = (min(1.0, max(0.0, sx / cw)), min(1.0, max(0.0, sy / ch)))
            if kind == "mousemove":
                now = time.monotonic()
                if now - self._last_move_emit < 0.015:
                    return
                self._last_move_emit = now
            self.on_input({
                "type": kind, "button": btn, "buttons": int(wp) & 0x1F,
                "x": int(sx), "y": int(sy), "width": cw, "height": ch,
                "shiftKey": shift_down, "ctrlKey": ctrl_down, "altKey": alt_down,
            })

    def _init_d3d11(self, hwnd, width, height):
        scd = DXGI_SWAP_CHAIN_DESC()
        scd.BufferDesc.Width = width
        scd.BufferDesc.Height = height
        scd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM
        scd.SampleDesc.Count = 1
        scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT
        scd.BufferCount = 2
        scd.OutputWindow = hwnd
        scd.Windowed = True
        scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD

        swapchain = ctypes.c_void_p()
        device = ctypes.c_void_p()
        context = ctypes.c_void_p()
        feature_level = wt.UINT()
        hr = d3d11.D3D11CreateDeviceAndSwapChain(
            None, D3D_DRIVER_TYPE_HARDWARE, None, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            None, 0, D3D11_SDK_VERSION,
            ctypes.byref(scd), ctypes.byref(swapchain), ctypes.byref(device),
            ctypes.byref(feature_level), ctypes.byref(context),
        )
        if hr != 0:
            scd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD
            scd.BufferCount = 1
            hr = d3d11.D3D11CreateDeviceAndSwapChain(
                None, D3D_DRIVER_TYPE_HARDWARE, None, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None, 0, D3D11_SDK_VERSION,
                ctypes.byref(scd), ctypes.byref(swapchain), ctypes.byref(device),
                ctypes.byref(feature_level), ctypes.byref(context),
            )
        if hr != 0:
            raise RuntimeError(f"D3D11CreateDeviceAndSwapChain failed: 0x{hr & 0xffffffff:08x}")

        self._device = device.value
        self._context = context.value
        self._swapchain = swapchain.value
        self._tex_w = 0
        self._tex_h = 0

    def _ensure_texture(self, width, height):
        if self._tex is not None and self._tex_w == width and self._tex_h == height:
            return
        if self._cu_resource is not None:
            nvcuda.cuGraphicsUnregisterResource(self._cu_resource)
            self._cu_resource = None
        if self._tex is not None:
            _com_release(self._tex)
            self._tex = None

        desc = D3D11_TEXTURE2D_DESC()
        desc.Width = width
        desc.Height = height
        desc.MipLevels = 1
        desc.ArraySize = 1
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM
        desc.SampleDesc.Count = 1
        desc.Usage = D3D11_USAGE_DEFAULT
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE
        tex = ctypes.c_void_p()
        hr = _com_call(
            self._device, 5, ctypes.c_long,
            [ctypes.POINTER(D3D11_TEXTURE2D_DESC), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
            ctypes.byref(desc), None, ctypes.byref(tex),
        )
        if hr != 0 or not tex.value:
            raise RuntimeError(f"CreateTexture2D({width}x{height}) failed: 0x{hr & 0xffffffff:08x}")
        self._tex = tex.value
        self._tex_w = width
        self._tex_h = height

        res = ctypes.c_void_p()
        err = nvcuda.cuGraphicsD3D11RegisterResource(ctypes.byref(res), self._tex, 0)
        _check_cu(err, "cuGraphicsD3D11RegisterResource")
        self._cu_resource = res.value

    def set_hair_fx(self, effect):
        self._pending_fx = effect or {}

    def _sync_hair_fx(self):
        pending = getattr(self, "_pending_fx", None)
        if pending is None or not getattr(self, "_fx_controls", None):
            return
        self._pending_fx = None
        self._syncing_fx = True
        try:
            preset = pending.get("preset", "off")
            user32.SendMessageW(self._fx_controls["preset"],0x014E,("off","dreads","waves","curls","fill").index(preset),0)
            for key, _, _, _ in self._fx_fields:
                control = self._fx_controls[key]
                user32.EnableWindow(control,bool(pending))
                if user32.GetFocus() != control:
                    user32.SetWindowTextW(control,str(pending.get(key,"")))
        finally:
            self._syncing_fx = False

    def _present_on_window_thread(self, dev_ptr, width, height):
        if self._closed or self._device is None or self._swapchain is None:
            return
        st = self._pending_status
        if st is not None:
            self._pending_status = None
            self._last_status_text = st
            if self._status_hwnd and not self._busy_active:
                user32.SetWindowTextW(self._status_hwnd, st)
        tg = self._pending_toggles
        tool_sync = self._pending_tool
        changed = False
        if tg is not None:
            self._pending_toggles = None
            for k, v in tg.items():
                if self._toggles.get(k) != v:
                    self._toggles[k] = v
                    changed = True
        if tool_sync is not None:
            self._pending_tool = None
            if self._active_tool != tool_sync:
                self._active_tool = tool_sync
                changed = True
        if changed:
            self._sync_button_states()
        self._sync_hair_fx()
        self._pending_resize = None
        self._ensure_texture(width, height)
        if self._cu_event:
            _check_cu(nvcuda.cuStreamWaitEvent(None, self._cu_event, 0), "cuStreamWaitEvent")
        res_arr = (ctypes.c_void_p * 1)(self._cu_resource)
        _check_cu(nvcuda.cuGraphicsMapResources(1, res_arr, None), "MapResources")
        try:
            cu_array = ctypes.c_void_p()
            _check_cu(
                nvcuda.cuGraphicsSubResourceGetMappedArray(ctypes.byref(cu_array), self._cu_resource, 0, 0),
                "GetMappedArray",
            )
            cpy = CUDA_MEMCPY2D()
            cpy.srcMemoryType = CU_MEMORYTYPE_DEVICE
            cpy.srcDevice = int(dev_ptr)
            cpy.srcPitch = width * 4
            cpy.dstMemoryType = CU_MEMORYTYPE_ARRAY
            cpy.dstArray = cu_array.value
            cpy.WidthInBytes = width * 4
            cpy.Height = height
            _check_cu(nvcuda.cuMemcpy2DAsync_v2(ctypes.byref(cpy), None), "Memcpy2DAsync")
        finally:
            nvcuda.cuGraphicsUnmapResources(1, res_arr, None)

        backbuffer = ctypes.c_void_p()
        hr = _com_call(
            self._swapchain, 9, ctypes.c_long,
            [wt.UINT, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
            0, ctypes.byref(IID_ID3D11Texture2D), ctypes.byref(backbuffer),
        )
        if hr == 0 and backbuffer.value:
            bb_desc = D3D11_TEXTURE2D_DESC()
            _com_call(
                backbuffer.value, 10, None,
                [ctypes.POINTER(D3D11_TEXTURE2D_DESC)],
                ctypes.byref(bb_desc),
            )
            if int(bb_desc.Width) != int(width) or int(bb_desc.Height) != int(height):
                _com_release(backbuffer.value)
                backbuffer = ctypes.c_void_p()
                _com_call(
                    self._swapchain, 13, ctypes.c_long,
                    [wt.UINT, wt.UINT, wt.UINT, wt.UINT, wt.UINT],
                    0, int(width), int(height), DXGI_FORMAT_R8G8B8A8_UNORM, 0,
                )
                hr = _com_call(
                    self._swapchain, 9, ctypes.c_long,
                    [wt.UINT, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
                    0, ctypes.byref(IID_ID3D11Texture2D), ctypes.byref(backbuffer),
                )
                if hr == 0 and backbuffer.value:
                    _com_call(
                        backbuffer.value, 10, None,
                        [ctypes.POINTER(D3D11_TEXTURE2D_DESC)],
                        ctypes.byref(bb_desc),
                    )
        if hr == 0 and backbuffer.value:
            copy_w = min(int(width), int(bb_desc.Width))
            copy_h = min(int(height), int(bb_desc.Height))
            if copy_w > 0 and copy_h > 0:
                src_box = D3D11_BOX(0, 0, 0, copy_w, copy_h, 1)
                _com_call(
                    self._context, 46, None,
                    [ctypes.c_void_p, wt.UINT, wt.UINT, wt.UINT, wt.UINT, ctypes.c_void_p, wt.UINT, ctypes.POINTER(D3D11_BOX)],
                    backbuffer.value, 0, 0, 0, 0, self._tex, 0, ctypes.byref(src_box),
                )
            _com_release(backbuffer.value)

        _com_call(self._swapchain, 8, ctypes.c_long, [wt.UINT, wt.UINT], 0, 0)

    def _cleanup_d3d11(self):
        if self._cu_resource is not None:
            try:
                nvcuda.cuGraphicsUnregisterResource(self._cu_resource)
            except Exception:
                pass
            self._cu_resource = None
        if self._tex is not None:
            _com_release(self._tex)
            self._tex = None
        if self._swapchain is not None:
            _com_release(self._swapchain)
            self._swapchain = None
        if self._context is not None:
            _com_release(self._context)
            self._context = None
        if self._device is not None:
            _com_release(self._device)
            self._device = None

    def present_cuda(self, dev_ptr, width, height, cuda_stream=0):
        """Copy an (H, W, 4) uint8 CUDA device buffer into the D3D11 swapchain and Present."""
        canvas_hwnd = self._canvas_hwnd
        if self._closed or not canvas_hwnd:
            return False
        if self._cu_event:
            _check_cu(
                nvcuda.cuEventRecord(self._cu_event, ctypes.c_void_p(cuda_stream)),
                "cuEventRecord",
            )
        self._present_done.clear()
        self._present_error = None
        self._pending_frame = (int(dev_ptr), int(width), int(height))
        if not user32.PostMessageW(canvas_hwnd, WM_APP_PRESENT, 0, 0):
            return False
        self._present_done.wait(timeout=2.0)
        if self._present_error is not None:
            raise self._present_error
        return not self._closed

    def close(self):
        hwnd = self._hwnd
        self._closed = True
        self._present_done.set()
        if hwnd:
            user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._thread = None
        if self._cu_event is not None:
            try:
                nvcuda.cuEventDestroy_v2(self._cu_event)
            except Exception:
                pass
            self._cu_event = None
