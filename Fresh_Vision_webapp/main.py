import streamlit as st
import tensorflow as tf
import numpy as np

# tensor flow model prediction

def model_prediction(test_image):
    model = tf.keras.models.load_model("fresh_vision.h5")
    image = tf.keras.preprocessing.image.load_img(test_image,target_size=(64,64))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr]) #converting single image to batch
    prediction = model.predict(input_arr)
    return np.argmax(prediction) # return index of max element



#sidebar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select page",["Home","About Project"])

#main page

if(app_mode =="Home"):
    st.markdown("""<style>.stApp{background-color:#90e0ef;}</style>""",unsafe_allow_html=True)
    image_path = "E:\Project\Fresh_Vision_webapp\home_img.jpg"
    st.image(image_path)
    st.markdown("<h1 style = 'text-align : center;'> Fresh Vision </h1>",unsafe_allow_html= True)
    st.markdown("<h2 style = 'text-align : center;'> A Fruit🍍 & vegetable🍅 Recognition Model  </h2>",unsafe_allow_html= True)
    st.markdown("<h3 style = 'text-align : center;'> Upload an Image to Identify Exotic Fruits & Fresh Veggies Instantly</h3>",unsafe_allow_html=True)
    st.markdown("<h3>  </h3>",unsafe_allow_html=True)
    


    #Prediction of model

    st.markdown("<h1 style = 'text-align : center;'> Let's Recognize The Image </h1>",unsafe_allow_html= True)
    st.markdown("**<h5> Knowledge, One image at a time</h5>**",unsafe_allow_html=True)
    test_image = st.file_uploader("Choose an Image:")
    if(st.button("Show Image")):
        st.image(test_image)
    
    #Predict button
    if(st.button ("Recognize")):
        st.write("Analyzing your Image...")
        result_index = model_prediction(test_image)
        #reading Labels
        with open('labels.txt') as f:
            content = f.readlines()
            label = []
            for i in content:
                label.append(i[:-1])
            st.success("Model is Recognizing it's a {} ".format(label[result_index]))
            

# About Project

elif(app_mode == "About Project"):
    st.markdown("""<style>.stApp{background-color:#48cae4;}</style>""",unsafe_allow_html=True)
    st.header("**About Project**")
    st.text("The Fruits and Vegetables Recognition System is a Deep learning-based application designed to automatically identify and classify various fruits and vegetables using image data.")
    st.subheader("**About Dataset**")
    st.text("This dataset encompasses images of various fruits and vegetables, providing a diverse collection for image recognition tasks. The included food items are:")
    st.code("Fruits: Banana, Apple, Pear, Grapes, Orange, Kiwi, Watermelon, Pomegranate, Pineapple, Mango")
    st.code("Vegetables: Cucumber, Carrot, Capsicum, Onion, Potato, Lemon, Tomato, Radish, Beetroot, Cabbage, Lettuce, Spinach, Soybean, Cauliflower, Bell Pepper, Chilli Pepper, Turnip, Corn, Sweetcorn, Sweet Potato, Paprika, Jalapeño, Ginger, Garlic, Peas, Eggplant")
    st.subheader("**Content**")
    st.text("The dataset is organized into three main folders:")
    st.text("Train: Contains 100 images per category.")
    st.text("Test: Contains 10 images per category.")
    st.text("Validation: Contains 10 images per category.")
