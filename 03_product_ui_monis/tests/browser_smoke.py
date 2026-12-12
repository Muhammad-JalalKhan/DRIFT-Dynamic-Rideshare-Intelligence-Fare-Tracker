"""Optional real-browser smoke check. Start app.py first; requires Selenium/Chrome."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


def main():
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1440,1080")
    options.set_capability("goog:loggingPrefs", {"browser": "ALL"})
    driver = webdriver.Chrome(options=options)
    wait = WebDriverWait(driver, 45)
    output = Path(__file__).resolve().parents[1] / ".artifacts"
    output.mkdir(exist_ok=True)
    try:
        driver.get("http://127.0.0.1:7860/ride")
        wait.until(lambda d: "Where would you like to go?" in d.find_element(By.ID, "rider-result").text)
        driver.find_element(By.ID, "rider-example-airport").click()
        wait.until(lambda d: "Estimated fare" in d.find_element(By.ID, "rider-result").text)
        wait.until(lambda d: "Midtown" in d.find_element(By.ID, "rider-pickup").text)
        wait.until(lambda d: d.execute_script("return !!document.querySelector('.js-plotly-plot')?._fullLayout?.map?._subplot?.map?.loaded()"))
        driver.save_screenshot(str(output / "rider-desktop.png"))
        driver.find_element(By.ID, "nav-driver").click()
        wait.until(lambda d: "Check an offer before you decide." in d.find_element(By.ID, "driver-result").text)
        driver.find_element(By.ID, "preset-city").click()
        wait.until(lambda d: d.find_element(By.ID, "driver-fare").get_attribute("value") == "18")
        assert driver.execute_script("return document.getElementById('driver-fare').checkValidity()")
        wait.until(lambda d: "Tip potential" in d.find_element(By.ID, "driver-result").text)
        wait.until(lambda d: d.execute_script("return !!document.querySelector('.js-plotly-plot')?._fullLayout?.map?._subplot?.map?.loaded()"))
        driver.save_screenshot(str(output / "driver-desktop.png"))
        driver.execute_script("document.querySelector('.route-map').scrollIntoView({block: 'center', behavior: 'instant'})")
        driver.save_screenshot(str(output / "driver-map.png"))
        driver.execute_script("window.scrollTo({top:0, behavior:'instant'})")
        wait.until(lambda d: d.execute_script("return window.scrollY === 0"))
        driver.find_element(By.ID, "nav-lab").click()
        wait.until(lambda d: "Understand how DRIFT works." in d.find_element(By.TAG_NAME, "main").text)
        wait.until(lambda d: "Typical fare:" in d.find_element(By.ID, "model-walkthrough-results").text)
        assert len(driver.find_elements(By.CSS_SELECTOR, ".model-use-card")) == 5
        driver.save_screenshot(str(output / "model-walkthrough-desktop.png"))
        for key in ["normal", "airport", "gouge", "idle"]:
            button = driver.find_element(By.ID, f"stress-{key}")
            driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", button)
            button.click()
            wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, f'#stress-result [data-scenario="{key}"]'))
        assert driver.find_element(By.ID, "lab-technical-models").get_attribute("open") is None
        driver.save_screenshot(str(output / "lab-desktop.png"))
        driver.set_window_size(390, 844)
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        assert driver.execute_script("return window.innerWidth") == 390
        for view in ["rider", "driver", "lab"]:
            driver.execute_script("window.scrollTo({top:0, behavior:'instant'})")
            driver.find_element(By.ID, f"nav-{view}").click()
            wait.until(lambda d: d.find_element(By.TAG_NAME, "h1").text)
            wait.until(lambda d: d.execute_script("return document.documentElement.scrollWidth <= window.innerWidth + 1"))
            driver.save_screenshot(str(output / f"{view}-mobile.png"))
        errors = [r for r in driver.get_log("browser") if r["level"] == "SEVERE" and ("http://127.0.0.1" in r["message"] or r.get("source") == "javascript")]
        assert not errors, json.dumps(errors, indent=2)
        print("PASS: three views, presets, four stress controls, mobile overflow, and local browser errors.")
        print(f"Screenshots: {output}")
    finally:
        driver.quit()


if __name__ == "__main__":
    main()
