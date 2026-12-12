"""Regression check: delayed callbacks must not blank the existing page."""
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait


def main():
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--window-size=1440,1080")
    driver = webdriver.Chrome(options=options)
    wait = WebDriverWait(driver, 40)
    try:
        driver.get("http://127.0.0.1:7860/driver")
        wait.until(lambda d: "Check an offer before you decide." in d.find_element(By.ID, "driver-result").text)
        driver.find_element(By.ID, "preset-airport").click()
        wait.until(lambda d: "Tip potential" in d.find_element(By.ID, "driver-result").text)
        wait.until(lambda d: d.find_element(By.ID, "preset-city").is_displayed())
        driver.execute_script("""
            const originalFetch = window.fetch;
            window.fetch = async function(...args) {
                const response = await originalFetch.apply(this, args);
                if (String(args[0]).includes('_dash-update-component')) {
                    await new Promise(resolve => setTimeout(resolve, 800));
                }
                return response;
            };
        """)

        def observe(action):
            driver.execute_script("""
                window.smoothCheck = {hidden: [], frames: 0, done: false};
                const until = performance.now() + 3500;
                function sample() {
                    for (const selector of ['main', '.control-rail', '#driver-result']) {
                        const element = document.querySelector(selector);
                        if (!element || !element.getBoundingClientRect().height ||
                            getComputedStyle(element).visibility === 'hidden') {
                            if (!window.smoothCheck.hidden.includes(selector)) window.smoothCheck.hidden.push(selector);
                        }
                    }
                    window.smoothCheck.frames++;
                    if (performance.now() < until) requestAnimationFrame(sample);
                    else window.smoothCheck.done = true;
                }
                requestAnimationFrame(sample);
            """)
            action()
            wait.until(lambda d: d.execute_script("return window.smoothCheck.done"))
            result = driver.execute_script("return window.smoothCheck")
            assert result["frames"] > 10, result
            assert not result["hidden"], f"Page flashed during callback: {result}"

        observe(lambda: driver.find_element(By.ID, "preset-city").click())
        wait.until(lambda d: d.find_element(By.ID, "driver-fare").get_attribute("value") == "18")

        def type_fare():
            field = driver.find_element(By.ID, "driver-fare")
            field.send_keys(Keys.CONTROL, "a")
            field.send_keys("45.50")

        observe(type_fare)
        wait.until(lambda d: not d.find_elements(By.CSS_SELECTOR, '[data-dash-is-loading="true"]'))
        assert driver.execute_script("return document.getElementById('driver-fare').checkValidity()")
        print("PASS: controls, existing results and page stay visible during delayed preset and fare callbacks.")
    finally:
        driver.quit()


if __name__ == "__main__":
    main()
