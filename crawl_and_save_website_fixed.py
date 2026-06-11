import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os
import time

def create_directory(path):
    """디렉토리 생성"""
    if not os.path.exists(path):
        os.makedirs(path)

def save_resource(url, folder, session):
    """리소스(HTML, CSS, JS, 이미지 등) 다운로드 및 저장"""
    try:
        response = session.get(url, timeout=10)
        response.raise_for_status()
        
        # URL에서 파일명 추출
        parsed_url = urlparse(url)
        filename = os.path.basename(parsed_url.path)
        
        # 파일명이 없거나 확장자가 없는 경우 index.html로 저장
        if not filename or '.' not in filename:
            filename = 'index.html'
            
        filepath = os.path.join(folder, filename)
        
        # 폴더가 존재하지 않으면 생성
        create_directory(os.path.dirname(filepath) if os.path.dirname(filepath) else folder)
        
        # 파일 저장
        with open(filepath, 'wb') as f:
            f.write(response.content)
            
        print(f"Saved: {filepath}")
        return filepath
    except Exception as e:
        print(f"Error saving {url}: {e}")
        return None

def crawl_website(base_url, output_folder):
    """웹사이트 크롤링 및 로컬 저장"""
    # 세션 생성 (쿠키 및 헤더 유지)
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    })
    
    # 출력 폴더 생성
    create_directory(output_folder)
    
    # 메인 페이지 다운로드
    try:
        response = session.get(base_url)
        response.raise_for_status()
        main_html = response.text
        
        # BeautifulSoup 객체 생성
        soup = BeautifulSoup(main_html, 'html.parser')
        
        # 모든 링크 수집
        links = []
        for link in soup.find_all('a', href=True):
            absolute_url = urljoin(base_url, link['href'])
            # 앵커 링크(#) 제외
            if absolute_url.startswith('#'):
                continue
            if urlparse(absolute_url).netloc == urlparse(base_url).netloc:
                links.append(absolute_url)
                
        # 중복 제거
        links = list(set(links))
        
        # 메인 페이지 저장
        with open(os.path.join(output_folder, 'index.html'), 'w', encoding='utf-8') as f:
            f.write(main_html)
        print("Main page saved")
        
        # 스타일시트 다운로드
        for css in soup.find_all('link', rel='stylesheet'):
            if css.get('href'):
                css_url = urljoin(base_url, css['href'])
                save_resource(css_url, output_folder, session)
                
        # 자바스크립트 파일 다운로드
        for script in soup.find_all('script', src=True):
            js_url = urljoin(base_url, script['src'])
            save_resource(js_url, output_folder, session)
            
        # 이미지 다운로드
        for img in soup.find_all('img', src=True):
            img_url = urljoin(base_url, img['src'])
            save_resource(img_url, output_folder, session)
            
        # 추가 페이지들 다운로드
        for link in links:
            time.sleep(1)  # 서버 부하 방지를 위한 지연
            try:
                page_response = session.get(link)
                page_response.raise_for_status()
                page_soup = BeautifulSoup(page_response.text, 'html.parser')
                
                # 페이지 내용 저장
                parsed_link = urlparse(link)
                page_filename = os.path.basename(parsed_link.path)
                if not page_filename or '.' not in page_filename:
                    page_filename = 'index.html'
                    
                # 하위 디렉토리 구조 유지
                page_path = os.path.join(output_folder, parsed_link.path.lstrip('/'))
                page_dir = os.path.dirname(page_path)
                create_directory(page_dir)
                
                with open(page_path, 'w', encoding='utf-8') as f:
                    f.write(str(page_soup))
                print(f"Page saved: {page_path}")
                
                # 페이지 내 리소스들 다운로드
                for css in page_soup.find_all('link', rel='stylesheet'):
                    if css.get('href'):
                        css_url = urljoin(base_url, css['href'])
                        save_resource(css_url, output_folder, session)
                        
                for script in page_soup.find_all('script', src=True):
                    js_url = urljoin(base_url, script['src'])
                    save_resource(js_url, output_folder, session)
                    
                for img in page_soup.find_all('img', src=True):
                    img_url = urljoin(base_url, img['src'])
                    save_resource(img_url, output_folder, session)
                    
            except Exception as e:
                print(f"Error processing {link}: {e}")
                
    except Exception as e:
        print(f"Error crawling main page: {e}")

if __name__ == "__main__":
    base_url = "https://cngone.kr/"
    desktop_path = os.path.join(os.path.expanduser("~"), "Desktop", "cngone_website")
    crawl_website(base_url, desktop_path)
    print(f"Website cloned to: {desktop_path}")