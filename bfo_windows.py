import logging
import queue
import threading

from selenium import webdriver

from ufcscraper.odds_scraper.bfo_scraper import BestFightOddsScraper


class BFOScraperWindows(BestFightOddsScraper):
    # Parche 1 (Windows): la clase original paraleliza con multiprocessing, que
    # en Windows usa spawn y necesita picklear la closure worker, el metodo bound
    # y los drivers de Selenium. Nada de eso es pickleable. El trabajo es I/O de
    # Selenium, asi que threads son equivalentes y no picklean nada. queue.Queue
    # y threading.Thread exponen la misma interfaz que usa scrape_BFO_odds.
    #
    # Parche 2 (cuelgue): en el worker original, si un perfil falla todos los
    # reintentos no se pone nada en result_queue, y el loop principal de
    # scrape_BFO_odds espera un resultado por peleador, asi que queda bloqueado
    # para siempre. Este worker siempre reporta (None, id_) al agotar reintentos.

    @classmethod
    def worker_constructor_target(cls, method):
        def worker(task_queue, result_queue, driver):
            while True:
                task = task_queue.get()
                if task is None:
                    break

                args, id_ = task
                done = False

                for attempt in range(cls.max_exception_retries + 1):
                    try:
                        result = method(*args, driver)
                        result_queue.put((result, id_))
                        done = True
                        break
                    except Exception as e:
                        logging.error(f"Attempt {attempt + 1} failed for task {task}: {e}")
                        logging.exception("Exception occurred")
                        try:
                            driver.quit()
                        except Exception:
                            pass
                        driver = webdriver.Chrome()

                if not done:
                    # el original no reportaba nada aca y colgaba al consumidor
                    result_queue.put((None, id_))

        return worker

    def get_parallel_odds_from_profile_urls(self, fighters_id, fighters_search_names, fighters_BFO_ids):
        task_queue = queue.Queue()
        result_queue = queue.Queue()

        for fighter_id, fighter_search_names, fighter_BFO_id in zip(
            fighters_id, fighters_search_names, fighters_BFO_ids
        ):
            task_queue.put(((fighter_BFO_id, fighter_search_names), fighter_id))

        worker_target = self.worker_constructor_target(self.get_odds_from_profile_urls)

        workers = [
            threading.Thread(
                target=worker_target,
                args=(task_queue, result_queue, driver),
                daemon=True,
            )
            for driver in self.drivers
        ]
        for worker in workers:
            worker.start()

        return result_queue, task_queue, workers