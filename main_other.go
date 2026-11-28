//go:build !windows

package main

import (
	"flag"
	"fmt"
	"net"
	"os"
	"os/exec"
	"runtime"

	"github.com/cstestcs/3dmodelbuilder/app"
)

// On non-Windows platforms (used for development and testing) the UI is
// served on localhost and opened in the default browser.
func main() {
	addr := flag.String("addr", "127.0.0.1:0", "listen address")
	noBrowser := flag.Bool("no-browser", false, "do not open a browser")
	flag.Parse()
	srv := app.NewServer()
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	url := srv.Serve(ln)
	done := make(chan struct{})
	srv.OnQuit = func() { close(done) }
	fmt.Println("3D Model Builder running at", url)
	if !*noBrowser {
		cmd := "xdg-open"
		if runtime.GOOS == "darwin" {
			cmd = "open"
		}
		exec.Command(cmd, url).Start()
	}
	<-done
}
