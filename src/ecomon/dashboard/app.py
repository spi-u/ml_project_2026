import streamlit as st

# папка не pages, иначе streamlit до запуска app.py строит свое меню по файлам
st.set_page_config(page_title="Экомонитор Камчатки", layout="wide")

pages = [
    st.Page("views/overview.py", title="Обзор", default=True),
    st.Page("views/bioacoustics.py", title="Биоакустика"),
    st.Page("views/camera_traps.py", title="Фотоловушки"),
    st.Page("views/water.py", title="Вода"),
    st.Page("views/thermal.py", title="Термальные поля"),
    st.Page("views/weather_air.py", title="Погода и воздух"),
    st.Page("views/journal.py", title="Журнал"),
]
st.navigation(pages).run()
