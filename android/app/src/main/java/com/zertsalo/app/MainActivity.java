package com.zertsalo.app;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import com.google.zxing.integration.android.IntentIntegrator;
import com.google.zxing.integration.android.IntentResult;

/**
 * Zertsalo — тонкая WebView-обёртка над сервером на ПК.
 * Сервер и модель работают на компьютере, приложение только
 * подключается к нему по ссылке с токеном (ввод или QR).
 */
public class MainActivity extends Activity {
    private static final String PREFS = "zertsalo";
    private static final String KEY_URL = "server_url";
    private static final int REQ_CAMERA = 42;
    private static final int REQ_FILE = 43;

    private static final int BG = Color.rgb(0x12, 0x30, 0x9e);
    private static final int MUTED = Color.rgb(0xa8, 0xb8, 0xdd);

    private FrameLayout root;
    private WebView web;
    private SharedPreferences prefs;
    private ValueCallback<Uri[]> fileCallback;

    private int dp(int v) {
        return (int) TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE);

        root = new FrameLayout(this);
        setContentView(root);

        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true); // токен живёт в localStorage
        web.setWebViewClient(new WebViewClient());
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView wv, ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                // загрузка аватарок персонажей
                fileCallback = callback;
                try {
                    startActivityForResult(params.createIntent(), REQ_FILE);
                } catch (Exception e) {
                    fileCallback = null;
                    return false;
                }
                return true;
            }
        });
        root.addView(web, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        Button gear = new Button(this);
        gear.setText("⚙");
        gear.setTextSize(18);
        gear.setAlpha(0.35f);
        gear.setBackgroundColor(Color.TRANSPARENT);
        gear.setLayoutParams(new FrameLayout.LayoutParams(dp(48), dp(48), Gravity.TOP | Gravity.END));
        gear.setOnClickListener(v -> showServerDialog());
        root.addView(gear);

        String saved = prefs.getString(KEY_URL, null);
        if (saved == null) {
            showSetupScreen();
        } else {
            web.loadUrl(saved);
        }
    }

    // ---------- экран первого подключения ----------

    private void showSetupScreen() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER);
        box.setPadding(dp(32), dp(32), dp(32), dp(32));
        box.setBackgroundColor(BG);
        box.setTag("setup");

        ImageView icon = new ImageView(this);
        icon.setImageResource(R.mipmap.ic_launcher);
        LinearLayout.LayoutParams ip = new LinearLayout.LayoutParams(dp(96), dp(96));
        ip.gravity = Gravity.CENTER_HORIZONTAL;
        ip.bottomMargin = dp(18);
        box.addView(icon, ip);

        TextView title = new TextView(this);
        title.setText("Zertsalo");
        title.setTextColor(Color.WHITE);
        title.setTextSize(26);
        title.setGravity(Gravity.CENTER);
        box.addView(title);

        TextView hint = new TextView(this);
        hint.setText("Запустите сервер на ПК и вставьте ссылку\nиз консоли (с ?token=...) или отсканируйте QR");
        hint.setTextColor(MUTED);
        hint.setTextSize(14);
        hint.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams hp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hp.topMargin = dp(8);
        hp.bottomMargin = dp(20);
        box.addView(hint, hp);

        EditText input = new EditText(this);
        input.setHint("http://192.168.1.50:3000/?token=…");
        input.setTextColor(Color.WHITE);
        input.setHintTextColor(MUTED);
        input.setSingleLine(true);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        LinearLayout.LayoutParams ep = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        ep.bottomMargin = dp(12);
        box.addView(input, ep);

        Button connect = new Button(this);
        connect.setText("Подключиться");
        box.addView(connect, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        Button scan = new Button(this);
        scan.setText("Сканировать QR");
        box.addView(scan, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        connect.setOnClickListener(v -> {
            String url = input.getText().toString().trim();
            if (url.isEmpty()) { toast("Введите ссылку"); return; }
            connect(normalize(url));
        });
        scan.setOnClickListener(v -> startQr());

        root.addView(box, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
    }

    // ---------- логика ----------

    private String normalize(String url) {
        return url.startsWith("http") ? url : "http://" + url;
    }

    private void connect(String url) {
        prefs.edit().putString(KEY_URL, url).apply();
        View setup = root.findViewWithTag("setup");
        if (setup != null) root.removeView(setup);
        web.loadUrl(url);
    }

    private void startQr() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
            return;
        }
        new IntentIntegrator(this)
                .setDesiredBarcodeFormats(IntentIntegrator.QR_CODE)
                .setPrompt("Наведите на QR из Zertsalo")
                .setBeepEnabled(false)
                .setOrientationLocked(false)
                .initiateScan();
    }

    private void showServerDialog() {
        EditText input = new EditText(this);
        input.setText(prefs.getString(KEY_URL, ""));
        input.setSingleLine(true);
        FrameLayout wrap = new FrameLayout(this);
        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.leftMargin = dp(20);
        lp.rightMargin = dp(20);
        wrap.addView(input, lp);
        new AlertDialog.Builder(this)
                .setTitle("Адрес сервера")
                .setView(wrap)
                .setPositiveButton("Сохранить", (d, w) -> {
                    String url = input.getText().toString().trim();
                    if (!url.isEmpty()) connect(normalize(url));
                })
                .setNeutralButton("QR", (d, w) -> startQr())
                .setNegativeButton("Отмена", null)
                .show();
    }

    private void toast(String msg) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
    }

    // ---------- колбэки ----------

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == REQ_CAMERA && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startQr();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        if (requestCode == REQ_FILE) {
            // выбор файла (аватарка)
            if (fileCallback != null) {
                Uri[] res = WebChromeClient.FileChooserParams.parseResult(resultCode, data);
                fileCallback.onReceiveValue(res);
                fileCallback = null;
            }
            return;
        }
        IntentResult r = IntentIntegrator.parseActivityResult(requestCode, resultCode, data);
        if (r != null) {
            if (r.getContents() != null) {
                String url = r.getContents().trim();
                if (url.startsWith("http")) connect(url);
                else toast("Это не ссылка Zertsalo");
            }
            return;
        }
        super.onActivityResult(requestCode, resultCode, data);
    }

    @Override
    public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }
}
