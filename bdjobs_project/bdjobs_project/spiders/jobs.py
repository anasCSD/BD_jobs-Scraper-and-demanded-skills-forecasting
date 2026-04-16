import scrapy
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time


class JobsSpider(scrapy.Spider):
    name = "jobs"

    # ✅ Add more category IDs to scrape more jobs
    CATEGORY_IDS = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20
    ]

    def start_requests(self):
        options = webdriver.ChromeOptions()
        # options.add_argument("--headless")
        self.driver = webdriver.Chrome(options=options)
        self.seen_links = set()  # ✅ track duplicates across categories

        for cat_id in self.CATEGORY_IDS:
            links = self.scrape_listing_page(cat_id)
            print(f"✅ Category {cat_id}: {len(links)} new links")

            for link in links:
                item = self.parse_job_selenium(link)
                if item:
                    yield item

    def scrape_listing_page(self, cat_id):
        """Scroll through a category listing and collect job links."""
        url = f"https://bdjobs.com/h/jobs?lang=en&fcatId={cat_id}"
        self.driver.get(url)

        wait = WebDriverWait(self.driver, 15)

        try:
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "app-job-card")))
        except:
            print(f"⚠️ No jobs found for category {cat_id}")
            return []

        last_height = self.driver.execute_script("return document.body.scrollHeight")
        no_change_count = 0

        for _ in range(30):
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(3)
            new_height = self.driver.execute_script("return document.body.scrollHeight")

            if new_height == last_height:
                no_change_count += 1
                if no_change_count >= 3:
                    break
            else:
                no_change_count = 0

            last_height = new_height

        job_cards = self.driver.find_elements(By.CSS_SELECTOR, "app-job-card a[href]")

        # ✅ Only return links we haven't seen before
        new_links = []
        for card in job_cards:
            href = card.get_attribute("href")
            if href and href not in self.seen_links:
                self.seen_links.add(href)
                new_links.append(href)

        return new_links

    def parse_job_selenium(self, url):
        try:
            self.driver.get(url)
            wait = WebDriverWait(self.driver, 15)
            print(f"  Parsing: {url}")

            wait.until(EC.presence_of_element_located((By.XPATH, "//h2")))
            time.sleep(2)

            def safe_get(xpath):
                try:
                    return self.driver.find_element(By.XPATH, xpath).text.strip()
                except:
                    return ""

            def get_value(label):
                try:
                    return self.driver.find_element(
                        By.XPATH,
                        f"//*[contains(text(),'{label}')]/following-sibling::*"
                    ).text.strip()
                except:
                    return ""

            title    = safe_get("//h2[2]")
            company  = safe_get("//h2[1]")
            location = get_value("Location")
            salary   = get_value("Salary")
            deadline = get_value("Application Deadline")
            category = get_value("Category")

            # ── SKILLS ──────────────────────────────────────────────
            skills = []
            try:
                skill_els = self.driver.find_elements(By.XPATH, "//*[@id='skills']//button")
                skills = [s.text.strip() for s in skill_els if s.text.strip()]
            except:
                pass

            if not skills:
                try:
                    skill_els = self.driver.find_elements(
                        By.XPATH,
                        "//*[contains(@class,'skill') or contains(@class,'tag') or contains(@class,'chip')]"
                    )
                    skills = [s.text.strip() for s in skill_els if s.text.strip()]
                except:
                    pass

            # ── DESCRIPTION ─────────────────────────────────────────
            description = []
            for section_id in ["requirements", "responsibilities", "job-description", "details"]:
                try:
                    els = self.driver.find_elements(By.XPATH, f"//*[@id='{section_id}']//li")
                    description = [e.text.strip() for e in els if e.text.strip()]
                    if description:
                        break
                except:
                    continue

            if not description:
                try:
                    all_li = self.driver.find_elements(
                        By.XPATH,
                        "//main//li | //article//li | //section//li | //*[contains(@class,'job')]//li"
                    )
                    description = [
                        li.text.strip() for li in all_li
                        if li.text.strip() and len(li.text.strip()) > 10
                    ]
                except:
                    pass

            # Deduplicate description
            seen = set()
            clean_desc = []
            for item in description:
                if item not in seen and len(item) > 10:
                    seen.add(item)
                    clean_desc.append(item)

            print(f"    → {title} @ {company}")

            return {
                "url": url,
                "title": title,
                "company": company,
                "location": location,
                "salary": salary,
                "deadline": deadline,
                "category": category,
                "description": clean_desc,
                "skills": skills,
            }

        except Exception as e:
            print(f"❌ ERROR on {url}: {e}")
            return None

    def closed(self, reason):
        self.driver.quit()