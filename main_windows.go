//go:build windows

package main

import (
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"

	webview2 "github.com/jchv/go-webview2"
	"golang.org/x/sys/windows"

	"github.com/cstestcs/3dmodelbuilder/app"
)

var (
	comdlg32        = windows.NewLazySystemDLL("comdlg32.dll")
	procGetSaveFile = comdlg32.NewProc("GetSaveFileNameW")
	user32          = windows.NewLazySystemDLL("user32.dll")
	procMessageBoxW = user32.NewProc("MessageBoxW")
)

type openFileNameW struct {
	lStructSize       uint32
	hwndOwner         uintptr
	hInstance         uintptr
	lpstrFilter       *uint16
	lpstrCustomFilter *uint16
	nMaxCustFilter    uint32
	nFilterIndex      uint32
	lpstrFile         *uint16
	nMaxFile          uint32
	lpstrFileTitle    *uint16
	nMaxFileTitle     uint32
	lpstrInitialDir   *uint16
	lpstrTitle        *uint16
	Flags             uint32
	nFileOffset       uint16
	nFileExtension    uint16
	lpstrDefExt       *uint16
	lCustData         uintptr
	lpfnHook          uintptr
	lpTemplateName    *uint16
	pvReserved        uintptr
	dwReserved        uint32
	FlagsEx           uint32
}

func saveFileDialog(owner uintptr, defaultName string) string {
	buf := make([]uint16, 1024)
	copy(buf, windows.StringToUTF16(defaultName))
	filter := windows.StringToUTF16("FBX model (*.fbx)\x00*.fbx\x00All files (*.*)\x00*.*\x00")
	title, _ := windows.UTF16PtrFromString("Export FBX")
	ext, _ := windows.UTF16PtrFromString("fbx")
	ofn := openFileNameW{
		hwndOwner:    owner,
		lpstrFilter:  &filter[0],
		nFilterIndex: 1,
		lpstrFile:    &buf[0],
		nMaxFile:     uint32(len(buf)),
		lpstrTitle:   title,
		lpstrDefExt:  ext,
		Flags:        0x2 | 0x800 | 0x8, // OVERWRITEPROMPT | PATHMUSTEXIST | NOCHANGEDIR
	}
	ofn.lStructSize = uint32(unsafe.Sizeof(ofn))
	r, _, _ := procGetSaveFile.Call(uintptr(unsafe.Pointer(&ofn)))
	if r == 0 {
		return ""
	}
	return windows.UTF16ToString(buf)
}

func messageBox(text, caption string) {
	t, _ := windows.UTF16PtrFromString(text)
	c, _ := windows.UTF16PtrFromString(caption)
	procMessageBoxW.Call(0, uintptr(unsafe.Pointer(t)), uintptr(unsafe.Pointer(c)), 0x40)
}

func main() {
	srv := app.NewServer()
	url, err := srv.Listen()
	if err != nil {
		messageBox("Could not start the local UI server: "+err.Error(), "3D Model Builder")
		os.Exit(1)
	}
	dataDir := filepath.Join(os.Getenv("LOCALAPPDATA"), "3DModelBuilder", "WebView2")
	os.MkdirAll(dataDir, 0o755)
	w := webview2.NewWithOptions(webview2.WebViewOptions{
		Debug:     false,
		AutoFocus: true,
		DataPath:  dataDir,
		WindowOptions: webview2.WindowOptions{
			Title:  "3D Model Builder",
			Width:  1600,
			Height: 950,
			Center: true,
		},
	})
	if w == nil {
		// WebView2 runtime missing: fall back to the default browser.
		log.Println("WebView2 unavailable, opening browser")
		done := make(chan struct{})
		srv.OnQuit = func() { close(done) }
		exec.Command("rundll32", "url.dll,FileProtocolHandler", url+"?browser=1").Start()
		messageBox("The Microsoft Edge WebView2 runtime was not found, so 3D Model Builder opened in your web browser instead.\n\nEverything still runs locally and offline. Use the Quit button in the page (or close this program from Task Manager) when finished.", "3D Model Builder")
		<-done
		return
	}
	defer w.Destroy()
	hwnd := uintptr(w.Window())
	srv.Save = func(name string) (string, error) {
		ch := make(chan string, 1)
		w.Dispatch(func() { ch <- saveFileDialog(hwnd, name) })
		return <-ch, nil
	}
	srv.OnQuit = func() { w.Dispatch(func() { w.Terminate() }) }
	w.SetSize(1600, 950, webview2.HintNone)
	w.Navigate(url)
	w.Run()
}

var _ = syscall.Getpid
