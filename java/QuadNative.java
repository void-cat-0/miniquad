package quad_native;

import android.view.Surface;

// Java force the MainActivity class to belong to a specially named package
// this package name is forced to be different for each app
// and Java do not have any way to specify a native symbol lookup name..
// To workaround this - all native callbakcks lives in QuadNative class
public class QuadNative {
    // belongs to MainActivity class
    public native static void activityOnCreate(Object activity);
    public native static void activityOnResume();
    public native static void activityOnPause();
    public native static void activityOnDestroy();

    // belongs to QuadSurface class
    public native static void surfaceOnSurfaceCreated(Surface surface);
    public native static void surfaceOnSurfaceDestroyed(Surface surface);
    public native static void surfaceOnTouch(int id, int phase, float x, float y, long time);
    public native static void surfaceOnSurfaceChanged(Surface surface, int width, int height);
    public native static void surfaceOnKeyDown(int keycode);
    public native static void surfaceOnKeyUp(int keycode);
    public native static void surfaceOnCharacter(int character);
    public native static void surfaceOnImePreedit(String text);
    public native static void surfaceOnImeCommit(String text);
    public native static void surfaceOnImeStateChanged(String text, int selectionStart, int selectionEnd, int composingStart, int composingEnd, long elementId);
    public native static void surfaceOnImeAction(int actionCode, long session);
    // Soft keyboard frame in surface pixels; empty when hidden.
    public native static void surfaceOnKeyboard(boolean visible, int x, int y, int width, int height);

    // belongs to MainActivity class: the file picker closed. Paths of the
    // copies in the cache, and the names the person saw.
    public native static void filesPicked(String[] paths, String[] names);
}
