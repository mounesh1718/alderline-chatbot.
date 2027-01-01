"""Headless web integration test using the installed Edge browser."""
import asyncio
import json
from pathlib import Path
import re

from playwright.async_api import async_playwright


async def main():
    report={'checks':{},'responses':[]}
    output=Path('data/ui_verification.json')
    screenshots=Path('data/screenshots');screenshots.mkdir(parents=True,exist_ok=True)
    try:
        async with async_playwright() as playwright:
            browser=await playwright.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True)
            page=await browser.new_page(viewport={'width':1280,'height':900})
            await page.goto('http://127.0.0.1:5173',wait_until='networkidle')
            report['checks']['existing_layout']=await page.get_by_role('heading',name='How can I help?').is_visible()
            report['checks']['microphone_control_present']=await page.get_by_role('button',name='Start voice input').is_visible()
            await page.get_by_role('button',name='Switch to dark mode').click()
            report['checks']['dark_mode']='dark' in await page.locator('.app-shell').get_attribute('class')
            questions=['Hello','Can I return eligible standard merchandise five days after delivery?']
            for index,question in enumerate(questions):
                await page.get_by_role('textbox',name='Your message').fill(question)
                async with page.expect_response(lambda r:r.url.endswith('/api/chat') and r.request.method=='POST',timeout=45000) as response_wait:
                    await page.get_by_role('button',name='Send message').click()
                    report['checks']['duplicate_submission_guard']=await page.get_by_role('button',name='Send message').is_disabled()
                response=await response_wait.value
                body=await response.json()
                report['responses'].append({'question':question,'http_status':response.status,'response':body})
                await page.locator('.message-row.assistant .answer').nth(index).wait_for()
            answers=await page.locator('.message-row.assistant .answer').all_inner_texts()
            report['checks']['greeting_rendered']=bool(answers and 'help' in answers[0].lower())
            report['checks']['policy_answer_rendered']=bool(len(answers)>1 and '14' in answers[1] and report['responses'][1]['response']['status']=='success')
            report['checks']['no_internal_ids_or_scores']=not bool(re.search(r'\[S\d+\]|rrf_score|cosine_distance|embedding|chroma|elasticsearch',' '.join(answers),re.I))
            report['checks']['server_session_reused']=len({r['response'].get('session_id') for r in report['responses']})==1
            await page.screenshot(path=str(screenshots/'query-ui-dark.png'),full_page=True)
            await page.get_by_role('button',name='Switch to light mode').click()
            report['checks']['light_mode']='light' in await page.locator('.app-shell').get_attribute('class')
            await page.screenshot(path=str(screenshots/'query-ui-light.png'),full_page=True)
            await browser.close()
        report['status']='passed' if all(report['checks'].values()) else 'failed'
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':asyncio.run(main())
